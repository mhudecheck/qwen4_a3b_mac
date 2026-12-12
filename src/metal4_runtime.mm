#ifdef QWEN4_HOST_TIMING
#include "host_timing.hpp"
#endif
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <dispatch/dispatch.h>

#include "qwen4/metal4_runtime.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <exception>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <regex>
#include <stdexcept>
#include <system_error>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <sys/mman.h>
#include <unistd.h>

namespace qwen4::metal4 {
namespace {

using U64 = std::uint64_t;
using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;
constexpr std::size_t buffer_slots = 31;
constexpr std::size_t threadgroup_slots = 31;

[[noreturn]] void fail(const std::string& message) {
    throw std::runtime_error("Metal 4: " + message);
}

std::string text(NSString* value) {
    const char* utf8 = value.UTF8String;
    return utf8 ? utf8 : "";
}

NSString* ns_text(std::string_view value) {
    if (value.empty()) return @"";
    NSString* result = [[NSString alloc] initWithBytes:value.data() length:value.size()
                                             encoding:NSUTF8StringEncoding];
    if (!result) fail("invalid UTF-8 in source, name, or label");
    return result;
}

[[noreturn]] void metal_error(const std::string& operation, NSError* error) {
    if (!error) fail(operation + " failed (Metal did not provide details)");
    fail(operation + ": " + text(error.localizedDescription) + " [" + text(error.domain) +
         " " + std::to_string(error.code) + "]");
}

std::string line_directive(const fs::path& path, std::size_t line) {
    std::string escaped;
    for (char ch : path.string()) {
        if (ch == '"' || ch == '\\') escaped += '\\';
        if (ch == '\n') escaped += "\\n";
        else if (ch == '\r') escaped += "\\r";
        else escaped += ch;
    }
    return "#line " + std::to_string(line) + " \"" + escaped + "\"\n";
}

// Expand quoted project includes one translation unit at a time. Leave angle
// includes (particularly Metal stdlib and MPP) to the runtime compiler.
class ShaderSource {
public:
    explicit ShaderSource(const fs::path& include_dir) : include_dir_(include_dir) {}

    std::string load(const fs::path& file) {
        std::string result;
        append(fs::canonical(file), result);
        return result;
    }

private:
    void append(const fs::path& file, std::string& out) {
        if (active_.size() >= 128 || !active_.insert(file).second)
            fail("cyclic or excessively nested shader include: " + file.string());
        std::ifstream in(file, std::ios::binary);
        if (!in) fail("cannot read shader source " + file.string());
        const auto id = file_ids_.try_emplace(file, file_ids_.size()).first->second;
        const auto guard = "QWEN4_RUNTIME_INCLUDE_" + std::to_string(id);
        static const std::regex include(R"re(^\s*#\s*include\s*"([^"]+)"\s*(?:/\*.*?\*/\s*)*(?://.*)?$)re");
        static const std::regex once(R"(^\s*#\s*pragma\s+once\s*(?:/\*.*?\*/\s*)*(?://.*)?$)");
        bool guarded = false;
        std::string body;
        std::size_t number = 0;
        bool block_comment = false;
        for (std::string line; std::getline(in, line);) {
            ++number;
            if (!line.empty() && line.back() == '\r') line.pop_back();
            std::smatch match;
            const auto first = line.find_first_not_of(" \t");
            const bool directive = !block_comment && first != std::string::npos && line[first] == '#';
            if (directive && std::regex_match(line, match, include)) {
                const fs::path relative(match[1].str());
                auto resolved = file.parent_path() / relative;
                if (!fs::is_regular_file(resolved)) resolved = include_dir_ / relative;
                if (fs::is_regular_file(resolved)) {
                    append(fs::canonical(resolved), body);
                    body += line_directive(file, number + 1);
                    continue;
                }
                // Let the compiler diagnose missing includes in active #if branches.
            } else if (directive && std::regex_match(line, once)) {
                guarded = true;
                body += '\n';
                continue;
            }
            // Do not interpret directive-looking lines inside multiline comments.
            char quote = 0;
            for (std::size_t i = 0; i < line.size(); ++i) {
                if (block_comment) {
                    if (line.compare(i, 2, "*/") == 0) { block_comment = false; ++i; }
                } else if (quote) {
                    if (line[i] == '\\') ++i;
                    else if (line[i] == quote) quote = 0;
                } else if (line.compare(i, 2, "//") == 0) {
                    break;
                } else if (line.compare(i, 2, "/*") == 0) {
                    block_comment = true;
                    ++i;
                } else if (line[i] == '\'' || line[i] == '"') {
                    quote = line[i];
                }
            }
            body += line + '\n';
        }
        if (in.bad()) fail("cannot read shader source " + file.string());
        if (guarded) out += "#ifndef " + guard + "\n#define " + guard + '\n';
        out += line_directive(file, 1);
        out += body;
        if (guarded) out += "#endif\n";
        active_.erase(file);
    }

    fs::path include_dir_;
    std::map<fs::path, std::size_t> file_ids_;
    std::unordered_set<fs::path> active_;
};

// Bound outstanding compiler tasks, including their source and diagnostic
// lifetimes. Each index owns a separate result. Publish on the caller thread
// only after all tasks drain, and report failures in deterministic input order.
template<class Operation>
void compile_parallel(std::size_t count, const Operation& op) {
    std::atomic<std::size_t> next{0};
    std::vector<std::exception_ptr> errors(count);
    auto* cursor = &next;
    auto* failures = errors.data();
    dispatch_apply(std::min<std::size_t>(count, 4), DISPATCH_APPLY_AUTO, ^(std::size_t) {
        for (;;) {
            const auto i = cursor->fetch_add(1, std::memory_order_relaxed);
            if (i >= count) break;
            @autoreleasepool {
                try { op(i); }
                catch (...) { failures[i] = std::current_exception(); }
            }
        }
    });
    for (const auto& error : errors) if (error) std::rethrow_exception(error);
}

id<MTLLibrary> compile_library(id<MTL4Compiler> compiler, NSString* source, NSString* label,
                               bool fast_math, NSError** error) {
    auto options = [MTLCompileOptions new];
    options.languageVersion = MTLLanguageVersion4_0;
    options.mathMode = fast_math ? MTLMathModeFast : MTLMathModeSafe;
    options.mathFloatingPointFunctions = fast_math ? MTLMathFloatingPointFunctionsFast
                                                   : MTLMathFloatingPointFunctionsPrecise;
    auto desc = [MTL4LibraryDescriptor new];
    desc.source = source;
    desc.options = options;
    desc.name = label;
    // Retain diagnostics in the completion handler. The macOS 26.6.2 API
    // validation wrapper can return a dangling NSError via the synchronous API.
    __block id<MTLLibrary> library = nil;
    __block NSError* diagnostic = nil;
    auto done = dispatch_semaphore_create(0);
    [compiler newLibraryWithDescriptor:desc completionHandler:^(id<MTLLibrary> result, NSError* failure) {
        library = result;
        diagnostic = failure;
        dispatch_semaphore_signal(done);
    }];
    dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
    if (error) *error = diagnostic;
    return library;
}

id<MTLComputePipelineState> create_pipeline(id<MTL4Compiler> compiler, id<MTLLibrary> library,
                                           NSString* name, bool enable_icb, NSError** error) {
    auto fn = [MTL4LibraryFunctionDescriptor new];
    fn.library = library;
    fn.name = name;
    auto desc = [MTL4ComputePipelineDescriptor new];
    desc.label = name;
    desc.computeFunctionDescriptor = fn;
    desc.supportIndirectCommandBuffers = enable_icb ? MTL4IndirectCommandBufferSupportStateEnabled
                                                    : MTL4IndirectCommandBufferSupportStateDisabled;
    __block id<MTLComputePipelineState> state = nil;
    __block NSError* diagnostic = nil;
    auto done = dispatch_semaphore_create(0);
    [compiler newComputePipelineStateWithDescriptor:desc compilerTaskOptions:nil
                                 completionHandler:^(id<MTLComputePipelineState> result, NSError* failure) {
        state = result;
        diagnostic = failure;
        dispatch_semaphore_signal(done);
    }];
    dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
    if (error) *error = diagnostic;
    return state;
}

bool probe_mpp(id<MTL4Compiler> compiler) {
    // Check a real MPP specialization instead of inferring support from a GPU name.
    constexpr auto source = R"msl(
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
kernel void qwen4_mpp_probe(tensor<device half, dextents<int, 2>> a,
                            tensor<device half, dextents<int, 2>> b,
                            tensor<device float, dextents<int, 2>> c) {
    constexpr auto desc = matmul2d_descriptor(64, 32);
    matmul2d<desc, execution_simdgroups<4>> op;
    op.run(a, b, c);
}
)msl";
    auto library = compile_library(compiler, ns_text(source), @"Qwen4 MPP probe", false, nullptr);
    return library && create_pipeline(compiler, library, @"qwen4_mpp_probe", false, nullptr);
}

id<MTLTensor> create_tensor(id<MTLBuffer> buffer, NSUInteger offset, MTLTensorDataType type,
                            const TensorView2D& layout, NSError** error) {
    const NSInteger shape[]{static_cast<NSInteger>(layout.extents[0]),
                            static_cast<NSInteger>(layout.extents[1])};
    const NSInteger strides[]{static_cast<NSInteger>(layout.strides[0]),
                              static_cast<NSInteger>(layout.strides[1])};
    auto desc = [MTLTensorDescriptor new];
    desc.dimensions = [[MTLTensorExtents alloc] initWithRank:2 values:shape];
    desc.strides = [[MTLTensorExtents alloc] initWithRank:2 values:strides];
    desc.dataType = type;
    desc.usage = MTLTensorUsageCompute;
    desc.resourceOptions = buffer.resourceOptions;
    return [buffer newTensorWithDescriptor:desc offset:offset error:error];
}

bool probe_int4(id<MTLDevice> device) {
    if (@available(macOS 26.4, *)) {
        auto buffer = [device newBufferWithLength:512 options:MTLResourceStorageModeShared];
        return buffer && create_tensor(buffer, 128, MTLTensorDataTypeInt4,
                                       {TensorElement::int4, {256, 2}, {1, 256}}, nullptr);
    }
    return false;
}

struct HostPageLock {
    HostPageLock(void* ptr, std::size_t size) : ptr(ptr), size(size) {
        if (::mlock(ptr, size) != 0) {
            const int code = errno;
            throw std::system_error(code, std::generic_category(), "Metal 4: cannot pin shared buffer pages");
        }
    }
    ~HostPageLock() { ::munlock(ptr, size); }
    void* ptr;
    std::size_t size;
};

double ms(Clock::duration elapsed) {
    return std::chrono::duration<double, std::milli>(elapsed).count();
}

constexpr U64 pack_gen_handle(std::uint32_t index, std::uint32_t generation) noexcept {
    return (static_cast<U64>(generation) << 32) | static_cast<U64>(index + 1u);
}

struct Completion {
    bool ready() const noexcept { return done.load(std::memory_order_acquire); }
    void join() noexcept {
        if (done.load(std::memory_order_acquire)) return;
        dispatch_group_wait(group, DISPATCH_TIME_FOREVER);
    }
    void reset_for_submit() noexcept {
        done.store(false, std::memory_order_relaxed);
        timing = {};
        error = nil;
        label = nil;
    }
    dispatch_group_t group = dispatch_group_create();
    std::atomic<bool> done{true};
    Timing timing{};
    Clock::time_point submitted{};
    NSError* error = nil;
    NSString* label = nil;
};

struct CompletionPool : std::enable_shared_from_this<CompletionPool> {
    std::mutex mutex;
    std::vector<std::unique_ptr<Completion>> free_list;

    std::shared_ptr<Completion> acquire() {
        std::unique_ptr<Completion> raw;
        {
            std::lock_guard lock(mutex);
            if (!free_list.empty()) {
                raw = std::move(free_list.back());
                free_list.pop_back();
            }
        }
        if (!raw) raw = std::make_unique<Completion>();
        raw->reset_for_submit();
        auto self = shared_from_this();
        return std::shared_ptr<Completion>(raw.release(), [self = std::move(self)](Completion* p) noexcept {
            if (!p) return;
            p->error = nil;
            p->label = nil;
            std::lock_guard lock(self->mutex);
            if (self->free_list.size() < 16) {
                self->free_list.emplace_back(p);
            } else {
                delete p;
            }
        });
    }
};

} // namespace

struct Metal4Runtime::Impl {
    struct Slot;
    struct Use {
        U64 last_batch = 0;
        std::uint32_t batches = 0;
    };
    struct Buffer {
        id<MTLBuffer> obj = nil;
        std::unique_ptr<HostPageLock> pages;
        Slot* constant_owner = nullptr;
        bool borrowed = false;
        std::size_t view_count = 0;
        U64 size = 0;
        MTLGPUAddress address = 0;
        ResidencyGroup residency = ResidencyGroup::base;
        Use use{};
    };
    struct Tensor {
        id<MTLTensor> obj;
        U64 backing;
        MTLResourceID resource;
        ResidencyGroup residency = ResidencyGroup::base;
        Use use{};
    };
    struct Pipeline {
        id<MTLComputePipelineState> state;
        U64 max_threads, static_memory;
        bool supports_icb = false;
    };
    struct ConstantChunk {
        BufferHandle handle;
        std::byte* data;
        U64 capacity, used;
        bool cached;
    };
    struct RecordedBinding {
        std::uint32_t index;
        id<MTLBuffer> buffer;
        U64 offset;
        MTLGPUAddress address;
    };
    struct RecordedTensor {
        std::uint32_t index;
        MTLResourceID resource;
    };
    struct RecordedDispatch {
        U64 pipeline_id;
        id<MTLComputePipelineState> pipeline;
        bool supports_icb;
        MTLSize grid;
        MTLSize tpg;
        DispatchMode mode;
        std::vector<RecordedBinding> buffers;
        std::vector<RecordedTensor> tensors;
        std::vector<ThreadgroupMemory> tg_memory;
        bool barrier_before = false;
    };
    struct RecordedCopy {
        id<MTLBuffer> src;
        U64 src_offset;
        id<MTLBuffer> dst;
        U64 dst_offset;
        U64 size;
        bool barrier_before = false;
    };
    struct RecordedOp {
        enum class Kind : std::uint8_t { dispatch, copy } kind;
        std::uint32_t index;
    };
    struct Slot {
        id<MTL4CommandAllocator> allocator = nil;
        id<MTL4CommandBuffer> commands = nil;
        id<MTL4ComputeCommandEncoder> encoder = nil;
        id<MTL4ArgumentTable> table = nil;
        std::string label_key;
        NSString* label = nil;
        std::uint32_t bound = 0, group_memory = 0;
        U64 pipeline = 0;
        bool encoded_work = false;
        bool reusable = false;
        bool pending_barrier = false;
        ResidencyGroup residency = ResidencyGroup::base;
        std::vector<Use*> uses;
        id<MTLBuffer> constant_arena = nil;
        std::vector<ConstantChunk> constants;
        std::vector<RecordedDispatch> recorded_dispatches;
        std::vector<RecordedCopy> recorded_copies;
        std::vector<RecordedOp> recorded_ops;
        U64 batch_id = 0;
        std::shared_ptr<Completion> completion;
        Clock::time_point started{};

        void track(Use& use) {
            if (use.last_batch == batch_id) return;
            // Buffer/tensor map entries stay at stable addresses across rehashes
            // and may not be erased while referenced by a slot or reusable batch.
            uses.push_back(&use);
            use.last_batch = batch_id;
            ++use.batches;
        }
    };
    struct ReusableBatch {
        struct Segment {
            enum class Kind : std::uint8_t { icb_range, direct_dispatch, copy } kind;
            bool barrier_before = false;
            std::uint32_t offset = 0;
            std::uint32_t count = 0;
        };
        Slot slot;
        id<MTLIndirectCommandBuffer> icb = nil;
        id<MTLComputePipelineState> first_icb_pipeline = nil;
        std::vector<Segment> segments;
        std::vector<RecordedDispatch> direct_dispatches;
        std::vector<RecordedCopy> copies;
        std::deque<std::shared_ptr<Completion>> in_flight;
    };
    struct ReusableBatchEntry {
        std::unique_ptr<ReusableBatch> batch;
        std::uint32_t generation = 1;
        bool active = false;
    };
    struct EventEntry {
        id<MTLSharedEvent> obj = nil;
        std::uint32_t generation = 1;
        bool active = false;
    };
    struct PendingSubmission {
        U64 id = 0;
        std::shared_ptr<Completion> completion;
    };

    DeviceInfo info{};
    id<MTLDevice> device = nil;
    id<MTL4Compiler> compiler = nil;
    id<MTL4CommandQueue> queue = nil;
    id<MTLHeap> heap = nil;
    id<MTLResidencySet> residency_base = nil;
    id<MTLResidencySet> residency_mtp = nil;
    bool unified_residency = true;
    bool queue_attached_base = false;
    bool dirty_base = false;
    bool dirty_mtp = false;
    bool keep_resident_base = false;
    U64 shared_bytes = 0;
    MTLSize max_group_dimensions{};
    U64 max_group_memory = 0;
    std::map<std::string, PipelineInfo, std::less<>> pipeline_names;
    std::vector<Pipeline> pipelines;
    std::unordered_map<U64, Buffer> buffers;
    std::unordered_map<U64, Tensor> tensors;
    std::deque<PendingSubmission> submissions;
    std::string deferred_error;
    std::shared_ptr<CompletionPool> completion_pool = std::make_shared<CompletionPool>();
    std::vector<Slot> slots;
    std::unique_ptr<ReusableBatch> pending_reusable;
    std::vector<ReusableBatchEntry> reusable_batches;
    std::mutex events_mutex;
    std::vector<EventEntry> events;
    Slot* active = nullptr;
    U64 next_id = 1;

    explicit Impl(const RuntimeOptions& options) {
        if (options.max_in_flight == 0) fail("max_in_flight must be nonzero");
        if (options.device_registry_id) {
            for (id<MTLDevice> candidate in MTLCopyAllDevices()) {
                if (candidate.registryID == *options.device_registry_id) { device = candidate; break; }
            }
            if (!device) fail("no device with registry ID " + std::to_string(*options.device_registry_id));
        } else {
            device = MTLCreateSystemDefaultDevice();
            if (!device) fail("no system default Metal device");
        }
        info = {text(device.name), device.registryID, device.recommendedMaxWorkingSetSize,
                device.maxBufferLength, bool(device.hasUnifiedMemory),
                bool([device supportsFamily:MTLGPUFamilyMetal4]), false, false};
        if (!info.supports_metal4) fail(info.name + " does not support Metal 4");
        max_group_dimensions = device.maxThreadsPerThreadgroup;
        max_group_memory = device.maxThreadgroupMemoryLength;

        NSError* error = nil;
        auto compiler_desc = [MTL4CompilerDescriptor new];
        compiler_desc.label = @"Qwen4 shader compiler";
        compiler = [device newCompilerWithDescriptor:compiler_desc error:&error];
        if (!compiler) metal_error("create compiler", error);
        auto queue_desc = [MTL4CommandQueueDescriptor new];
        queue_desc.label = @"Qwen4 command queue";
        queue = [device newMTL4CommandQueueWithDescriptor:queue_desc error:&error];
        if (!queue) metal_error("create command queue", error);
        auto base_desc = [MTLResidencySetDescriptor new];
        base_desc.label = @"Qwen4 base allocations";
        residency_base = [device newResidencySetWithDescriptor:base_desc error:&error];
        if (!residency_base) metal_error("create base residency set", error);
        auto mtp_desc = [MTLResidencySetDescriptor new];
        mtp_desc.label = @"Qwen4 MTP allocations";
        residency_mtp = [device newResidencySetWithDescriptor:mtp_desc error:&error];
        if (!residency_mtp) metal_error("create MTP residency set", error);
        dirty_base = true;
        dirty_mtp = true;
        if (options.static_heap_bytes) {
            auto desc = [MTLHeapDescriptor new];
            desc.size = options.static_heap_bytes;
            desc.storageMode = MTLStorageModePrivate;
            desc.hazardTrackingMode = MTLHazardTrackingModeUntracked;
            heap = [device newHeapWithDescriptor:desc];
            if (!heap) fail("cannot allocate static heap of " + std::to_string(options.static_heap_bytes) + " bytes");
            heap.label = @"Qwen4 static weights";
            add_residency(heap, ResidencyGroup::base);
        }
        slots.resize(options.max_in_flight);
        auto table_desc = [MTL4ArgumentTableDescriptor new];
        table_desc.maxBufferBindCount = buffer_slots;
        table_desc.initializeBindings = YES;
        for (auto& slot : slots) {
            slot.allocator = [device newCommandAllocator];
            slot.commands = [device newCommandBuffer];
            if (!slot.allocator || !slot.commands) fail("cannot create command allocator/buffer");
            slot.table = [device newArgumentTableWithDescriptor:table_desc error:&error];
            if (!slot.table) metal_error("create argument table", error);
        }
        commit_changes();
        // Default to one permanently-attached queue residency set (zero per-CB switching
        // overhead). set_unified_residency(false) detaches it for per-CB dual-set fallback.
        [queue addResidencySet:residency_base];
        queue_attached_base = true;
        info.supports_mpp_matmul = probe_mpp(compiler);
        info.supports_int4_tensor_views = probe_int4(device);
    }

    ~Impl() {
        cancel();
        for (auto& slot : slots) {
            if (slot.completion) slot.completion->join();
        }
        for (auto& entry : reusable_batches) {
            if (entry.active && entry.batch) teardown_reusable(*entry.batch);
        }
        for (auto& sub : submissions) {
            if (sub.completion) sub.completion->join();
        }
        submissions.clear();
        reusable_batches.clear();
        if (keep_resident_base) [residency_base endResidency];
        if (queue_attached_base) [queue removeResidencySet:residency_base];
        [residency_base removeAllAllocations];
        [residency_base commit];
        [residency_mtp removeAllAllocations];
        [residency_mtp commit];
    }

    static bool valid_resource_residency(ResidencyGroup group) noexcept {
        return group == ResidencyGroup::base || group == ResidencyGroup::mtp || group == ResidencyGroup::shared;
    }

    static bool valid_batch_residency(ResidencyGroup group) noexcept {
        return group == ResidencyGroup::base || group == ResidencyGroup::mtp;
    }

    bool residency_compatible(ResidencyGroup resource_group, ResidencyGroup batch_group) const noexcept {
        return unified_residency || resource_group == ResidencyGroup::shared || resource_group == batch_group;
    }

    id<MTLResidencySet> residency_for_batch(ResidencyGroup group) const noexcept {
        return (!unified_residency && group == ResidencyGroup::mtp) ? residency_mtp : residency_base;
    }

    void add_residency(id<MTLAllocation> alloc, ResidencyGroup group) {
        if (unified_residency) {
            [residency_base addAllocation:alloc];
            dirty_base = true;
            return;
        }
        if (group == ResidencyGroup::base || group == ResidencyGroup::shared) {
            [residency_base addAllocation:alloc];
            dirty_base = true;
        }
        if (group == ResidencyGroup::mtp || group == ResidencyGroup::shared) {
            [residency_mtp addAllocation:alloc];
            dirty_mtp = true;
        }
    }

    void remove_residency(id<MTLAllocation> alloc, ResidencyGroup group) noexcept {
        if (unified_residency) {
            [residency_base removeAllocation:alloc];
            dirty_base = true;
            return;
        }
        if (group == ResidencyGroup::base || group == ResidencyGroup::shared) {
            [residency_base removeAllocation:alloc];
            dirty_base = true;
        }
        if (group == ResidencyGroup::mtp || group == ResidencyGroup::shared) {
            [residency_mtp removeAllocation:alloc];
            dirty_mtp = true;
        }
    }

    U64 id_for_handle() {
        if (next_id == 0) fail("handle space exhausted");
        return next_id++;
    }

    Slot& recording() const {
        if (!active) fail("no active batch (call begin_batch or begin_reusable_batch first)");
        return *active;
    }

    id<MTLSharedEvent> shared_event(EventHandle handle) {
        const auto low = static_cast<std::uint32_t>(handle.id & 0xFFFFFFFFull);
        const auto gen = static_cast<std::uint32_t>(handle.id >> 32);
        if (!low) fail("invalid shared event handle " + std::to_string(handle.id));
        const auto index = low - 1u;
        std::lock_guard lock(events_mutex);
        if (index >= events.size() || !events[index].active || events[index].generation != gen)
            fail("invalid shared event handle " + std::to_string(handle.id));
        return events[index].obj;
    }

    ReusableBatchEntry& reusable_entry(ReusableBatchHandle handle) {
        const auto low = static_cast<std::uint32_t>(handle.id & 0xFFFFFFFFull);
        const auto gen = static_cast<std::uint32_t>(handle.id >> 32);
        if (!low) fail("invalid reusable batch handle " + std::to_string(handle.id));
        const auto index = low - 1u;
        if (index >= reusable_batches.size() || !reusable_batches[index].active ||
            reusable_batches[index].generation != gen || !reusable_batches[index].batch)
            fail("invalid reusable batch handle " + std::to_string(handle.id));
        return reusable_batches[index];
    }

    void record_dropped_error(U64 id, const Completion& completion) noexcept {
        if (completion.error && deferred_error.empty()) {
            const std::string label = text(completion.label);
            deferred_error = "submission " + std::to_string(id) +
                             (label.empty() ? "" : " ('" + label + "')") + ": " +
                             text(completion.error.localizedDescription) + " [" +
                             text(completion.error.domain) + " " +
                             std::to_string(completion.error.code) + "]";
        }
    }

    void check_deferred_error() {
        if (!deferred_error.empty()) {
            std::string message = std::move(deferred_error);
            deferred_error.clear();
            fail(message);
        }
    }

    void drain_stale_submissions() noexcept {
        // Keep up to slots.size() recently completed entries so pipelined callers
        // that submit multiple batches before calling wait() never lose a valid
        // handle due to fast GPU completion; evict older completed entries so
        // dropped Submission handles never leak and their GPU errors propagate.
        const std::size_t max_retained = slots.size();
        std::size_t ready_count = 0;
        for (const auto& entry : submissions) {
            if (entry.completion->ready()) ++ready_count;
        }
        if (ready_count <= max_retained) return;
        std::size_t to_evict = ready_count - max_retained;
        for (auto it = submissions.begin(); it != submissions.end() && to_evict > 0;) {
            if (it->completion->ready()) {
                record_dropped_error(it->id, *it->completion);
                it = submissions.erase(it);
                --to_evict;
            } else {
                ++it;
            }
        }
    }

    void teardown_reusable(ReusableBatch& rb) noexcept {
        for (auto& c : rb.in_flight) {
            if (c) c->join();
        }
        rb.in_flight.clear();
        if (rb.icb) {
            remove_residency(rb.icb, rb.slot.residency);
            rb.icb = nil;
        }
        for (auto* use : rb.slot.uses) --use->batches;
        rb.slot.uses.clear();
        for (const auto& chunk : rb.slot.constants) {
            erase_buffer(chunk.handle.id);
        }
        rb.slot.constants.clear();
        rb.slot.recorded_dispatches.clear();
        rb.slot.recorded_copies.clear();
        rb.slot.recorded_ops.clear();
    }

    Buffer& buffer(BufferHandle handle) {
        const auto it = buffers.find(handle.id);
        if (it == buffers.end()) fail("invalid buffer handle " + std::to_string(handle.id));
        return it->second;
    }

    BufferHandle register_buffer(Buffer resource, bool already_resident = false) {
        const BufferHandle handle{id_for_handle()};
        resource.size = resource.obj.length;
        resource.address = resource.obj.gpuAddress;
        const auto& stored = buffers.emplace(handle.id, std::move(resource)).first->second;
        if (!already_resident && !stored.obj.heap) {
            add_residency(stored.obj, stored.residency);
            if (stored.residency == ResidencyGroup::shared) shared_bytes += stored.size;
        }
        return handle;
    }

    Buffer& checked_slice(BufferSlice slice) {
        auto& resource = buffer(slice.buffer);
        if (slice.offset_bytes > resource.size || slice.size_bytes > resource.size - slice.offset_bytes)
            fail("buffer slice exceeds buffer " + std::to_string(slice.buffer.id));
        return resource;
    }

    Buffer& gpu_buffer(BufferSlice slice, const Slot& slot) {
        auto& resource = checked_slice(slice);
        if (resource.constant_owner && resource.constant_owner != &slot)
            fail("a constants slice may only be used by its own batch");
        if (!residency_compatible(resource.residency, slot.residency)) {
            const std::string lbl = text(resource.obj.label);
            fail("buffer " + std::to_string(slice.buffer.id) +
                 (lbl.empty() ? "" : " ('" + lbl + "')") +
                 " residency group does not match active batch residency");
        }
        return resource;
    }

    void commit_changes() {
        if (dirty_base) {
            [residency_base commit];
            dirty_base = false;
        }
        if (dirty_mtp) {
            [residency_mtp commit];
            dirty_mtp = false;
        }
    }

    void erase_buffer(U64 handle) noexcept {
        const auto it = buffers.find(handle);
        if (!it->second.obj.heap) {
            remove_residency(it->second.obj, it->second.residency);
            if (it->second.residency == ResidencyGroup::shared) shared_bytes -= it->second.size;
        }
        buffers.erase(it);
    }

    void recycle(Slot& slot) noexcept {
        for (auto* use : slot.uses) --use->batches;
        slot.uses.clear();
        for (const auto& chunk : slot.constants) {
            if (chunk.cached) buffers.erase(chunk.handle.id); // Invalidate the lease, keep the arena resident.
            else erase_buffer(chunk.handle.id);
        }
        slot.constants.clear();
        slot.group_memory = 0;
        slot.pipeline = 0;
        slot.encoded_work = false;
        slot.pending_barrier = false;
        slot.completion.reset();
        [slot.allocator reset];
    }

    void reap_completed() noexcept {
        for (auto& slot : slots) {
            if (slot.completion && slot.completion->ready()) recycle(slot);
        }
        for (auto& entry : reusable_batches) {
            if (!entry.active || !entry.batch) continue;
            auto& q = entry.batch->in_flight;
            while (!q.empty() && q.front()->ready()) q.pop_front();
        }
        drain_stale_submissions();
    }

    void end_recording(Slot& slot) {
        [slot.encoder endEncoding];
        slot.encoder = nil;
        [slot.commands endCommandBuffer];
        active = nullptr;
    }

    void cancel() noexcept {
        if (!active) return;
        if (active->reusable) {
            if (pending_reusable) {
                teardown_reusable(*pending_reusable);
                pending_reusable.reset();
            }
            active = nullptr;
            commit_changes();
            return;
        }
        auto& slot = *active;
        end_recording(slot);
        recycle(slot);
        commit_changes();
    }

    Submission commit_slot(Slot& slot, NSString* label, id<MTLSharedEvent> wait_ev = nil,
                           U64 wait_val = 0, ReusableBatch* owner = nullptr) {
        auto result = completion_pool->acquire();
        result->label = label;
        // Fresh feedback registration per commit: verified on macOS 26 / M5 Pro that
        // reusing an MTL4CommitOptions instance only delivers feedback on its first commit.
        auto options = [MTL4CommitOptions new];
        [options addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
            const auto now = Clock::now();
            result->error = feedback.error;
            result->timing.host_submit_to_feedback_ms = ms(now - result->submitted);
            const auto start = feedback.GPUStartTime;
            const auto end = feedback.GPUEndTime;
            if (start > 0 && end >= start && std::isfinite(end)) result->timing.gpu_ms = (end - start) * 1000;
            result->done.store(true, std::memory_order_release);
            dispatch_group_leave(result->group);
        }];
        const Submission submission{slot.batch_id};
        submissions.push_back({submission.id, result});
        if (owner) {
            try {
                owner->in_flight.push_back(result);
            } catch (...) {
                submissions.pop_back();
                throw;
            }
        }
        slot.completion = result;
        const id<MTL4CommandBuffer> commands[]{slot.commands};
        if (wait_ev) [queue waitForEvent:wait_ev value:wait_val];
        dispatch_group_enter(result->group);
        result->submitted = Clock::now();
        result->timing.host_encode_ms = ms(result->submitted - slot.started);
        [queue commit:commands count:1 options:options];
        return submission;
    }
};

Metal4Runtime::Metal4Runtime(const RuntimeOptions& options) {
    @autoreleasepool { impl_ = std::make_unique<Impl>(options); }
}

Metal4Runtime::~Metal4Runtime() {
    @autoreleasepool { impl_.reset(); }
}

const DeviceInfo& Metal4Runtime::device_info() const noexcept { return impl_->info; }

U64 Metal4Runtime::current_allocated_bytes() const noexcept { return impl_->device.currentAllocatedSize; }

U64 Metal4Runtime::residency_bytes(ResidencyGroup group) const noexcept {
    switch (group) {
    case ResidencyGroup::base: return impl_->residency_base.allocatedSize;
    case ResidencyGroup::mtp: return impl_->residency_mtp.allocatedSize;
    case ResidencyGroup::shared: return impl_->shared_bytes;
    }
    return 0;
}

bool Metal4Runtime::unified_residency() const noexcept { return impl_->unified_residency; }

void Metal4Runtime::set_unified_residency(bool enabled) {
    @autoreleasepool {
        if (impl_->active) fail("cannot change residency mode while a batch is recording");
        for (auto& slot : impl_->slots) {
            if (slot.completion) {
                slot.completion->join();
                impl_->recycle(slot);
            }
        }
        for (auto& entry : impl_->reusable_batches) {
            if (!entry.active || !entry.batch) continue;
            for (auto& c : entry.batch->in_flight) {
                if (c) c->join();
            }
            entry.batch->in_flight.clear();
        }
        for (auto& sub : impl_->submissions) {
            if (sub.completion) sub.completion->join();
        }
        impl_->reap_completed();
        impl_->check_deferred_error();

        if (impl_->unified_residency == enabled) {
            if (enabled && !impl_->queue_attached_base) {
                impl_->commit_changes();
                [impl_->queue addResidencySet:impl_->residency_base];
                impl_->queue_attached_base = true;
            } else if (!enabled && impl_->queue_attached_base) {
                [impl_->queue removeResidencySet:impl_->residency_base];
                impl_->queue_attached_base = false;
            }
            return;
        }

        if (impl_->keep_resident_base) {
            [impl_->residency_base endResidency];
            impl_->keep_resident_base = false;
        }
        if (impl_->queue_attached_base) {
            [impl_->queue removeResidencySet:impl_->residency_base];
            impl_->queue_attached_base = false;
        }
        [impl_->residency_base removeAllAllocations];
        [impl_->residency_mtp removeAllAllocations];
        impl_->unified_residency = enabled;

        if (impl_->heap) impl_->add_residency(impl_->heap, ResidencyGroup::base);
        for (const auto& [_, buf] : impl_->buffers) {
            if (!buf.obj.heap) impl_->add_residency(buf.obj, buf.residency);
        }
        for (const auto& slot : impl_->slots) {
            if (slot.constant_arena) impl_->add_residency(slot.constant_arena, ResidencyGroup::shared);
        }
        for (const auto& [_, tensor] : impl_->tensors) {
            if (!tensor.obj.heap) impl_->add_residency(tensor.obj, tensor.residency);
        }
        for (const auto& entry : impl_->reusable_batches) {
            if (entry.active && entry.batch && entry.batch->icb) {
                impl_->add_residency(entry.batch->icb, entry.batch->slot.residency);
            }
        }
        impl_->dirty_base = true;
        impl_->dirty_mtp = true;
        impl_->commit_changes();

        if (enabled) {
            [impl_->queue addResidencySet:impl_->residency_base];
            impl_->queue_attached_base = true;
        }
    }
}

void Metal4Runtime::compile_shaders(std::span<const std::string_view> entry_points,
                                    const ShaderCompileOptions& options,
                                    std::span<const std::string_view> fast_subset) {
    @autoreleasepool {
        std::map<std::string, PipelineInfo, std::less<>> requested;
        for (const auto name : entry_points) {
            if (name.empty()) fail("empty shader entry point");
            if (impl_->pipeline_names.contains(name) || !requested.try_emplace(std::string(name)).second)
                fail("duplicate requested shader entry point '" + std::string(name) + "'");
        }
        if (options.fast_math && !fast_subset.empty()) fail("cannot combine global fast math with a fast subset");
        std::unordered_set<std::string_view> selected;
        for (const auto name : fast_subset) {
            if (!requested.contains(name)) fail("unrequested fast shader '" + std::string(name) + "'");
            if (!selected.insert(name).second) fail("duplicate fast shader '" + std::string(name) + "'");
        }
        std::vector<fs::path> files;
        for (const auto& entry : fs::recursive_directory_iterator(options.source_dir)) {
            if (entry.path().extension() == ".metal" && entry.is_regular_file()) files.push_back(entry.path());
        }
        std::sort(files.begin(), files.end());
        if (files.empty()) fail("no .metal files in " + options.source_dir.string());

        struct Entry { id<MTLLibrary> library; fs::path file; };
        struct Libraries { id<MTLLibrary> base, fast; };
        std::map<std::string, Entry, std::less<>> exports;
        std::vector<Libraries> libraries(files.size());
        compile_parallel(files.size(), [&](std::size_t i) {
            const auto& file = files[i];
            NSString* source = ns_text(ShaderSource(options.project_include_dir).load(file));
            NSError* error = nil;
            auto library = compile_library(impl_->compiler, source, ns_text(file.string()), options.fast_math, &error);
            if (!library) metal_error("compile " + file.string(), error);
            libraries[i].base = library;
            if (selected.empty()) return;
            // Compile the second variant only for files exporting a selected
            // kernel. Resolve names against the original library exactly once.
            for (NSString* function in library.functionNames) {
                if (!selected.contains(text(function))) continue;
                auto fast = compile_library(impl_->compiler, source, ns_text(file.string() + ".fast"), true, &error);
                if (!fast) metal_error("compile fast variant of " + file.string(), error);
                libraries[i].fast = fast;
                break;
            }
        });
        for (std::size_t i = 0; i < libraries.size(); ++i) {
            const auto& lib = libraries[i];
            for (NSString* function in lib.base.functionNames) {
                auto name = text(function);
                if (!requested.contains(name)) continue;
                const Entry entry{selected.contains(name) ? lib.fast : lib.base, files[i]};
                const auto [it, added] = exports.try_emplace(name, entry);
                if (!added) fail("duplicate shader entry point '" + name + "' in " +
                                 it->second.file.string() + " and " + entry.file.string());
            }
        }

        struct Job { const std::string& name; const Entry& entry; PipelineInfo& info; };
        std::vector<Job> jobs;
        jobs.reserve(requested.size());
        for (auto& [name, info] : requested) {
            const auto it = exports.find(name);
            if (it == exports.end()) fail("missing compute entry point '" + name + "' in " + options.source_dir.string());
            jobs.push_back({name, it->second, info});
        }
        const auto first_id = impl_->pipelines.size() + 1;
        std::vector<Impl::Pipeline> states(jobs.size());
        compile_parallel(jobs.size(), [&](std::size_t i) {
            auto& [name, entry, info] = jobs[i];
            NSString* function_name = ns_text(name);
            auto function = [entry.library newFunctionWithName:function_name];
            if (!function || function.functionType != MTLFunctionTypeKernel)
                fail("'" + name + "' in " + entry.file.string() + " is not an unspecialized compute kernel");
            bool supports_icb = true;
            NSError* error = nil;
            auto state = create_pipeline(impl_->compiler, entry.library, function_name, true, &error);
            if (!state) {
                supports_icb = false;
                error = nil;
                state = create_pipeline(impl_->compiler, entry.library, function_name, false, &error);
            }
            if (!state) metal_error("create compute pipeline '" + name + "' from " + entry.file.string(), error);
            const auto max_threads = state.maxTotalThreadsPerThreadgroup;
            states[i] = {state, max_threads, state.staticThreadgroupMemoryLength, supports_icb};
            info = {{first_id + i}, static_cast<std::uint32_t>(state.threadExecutionWidth),
                    static_cast<std::uint32_t>(max_threads)};
        });
        // Publish only after every requested pipeline has compiled.
        impl_->pipelines.insert(impl_->pipelines.end(), states.begin(), states.end());
        impl_->pipeline_names.merge(requested);
    }
}

PipelineInfo Metal4Runtime::pipeline(std::string_view entry_point) const {
    const auto it = impl_->pipeline_names.find(entry_point);
    if (it == impl_->pipeline_names.end()) fail("unknown compute pipeline '" + std::string(entry_point) + "'");
    return it->second;
}

BufferHandle Metal4Runtime::allocate_buffer(U64 bytes, const BufferOptions& options, std::string_view label) {
    @autoreleasepool {
        if (!bytes || bytes > impl_->info.max_buffer_bytes)
            fail("invalid buffer length " + std::to_string(bytes) + " (device limit " +
                 std::to_string(impl_->info.max_buffer_bytes) + ")");
        if (options.pin_host_pages && options.storage != Storage::shared) fail("host pinning requires shared storage");
        if (!Impl::valid_resource_residency(options.residency)) fail("invalid buffer residency group");
        if (options.storage == Storage::static_heap && options.residency != ResidencyGroup::base)
            fail("static heap storage only supports base residency");
        constexpr auto private_options = MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked;
        id<MTLBuffer> buffer = nil;
        switch (options.storage) {
        case Storage::shared:
            buffer = [impl_->device newBufferWithLength:bytes
                                               options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
            break;
        case Storage::private_gpu:
            buffer = [impl_->device newBufferWithLength:bytes options:private_options];
            break;
        case Storage::static_heap:
            if (!impl_->heap) fail("static heap storage requested without a static heap");
            buffer = [impl_->heap newBufferWithLength:bytes options:private_options];
            break;
        default: fail("invalid buffer storage mode");
        }
        if (!buffer)
            throw BufferAllocationError("Metal 4: cannot allocate " + std::to_string(bytes) + " bytes for buffer '" +
                                        std::string(label) + "' (check available memory and heap space)");
        if (!label.empty()) buffer.label = ns_text(label);
        std::unique_ptr<HostPageLock> pages;
        if (options.pin_host_pages) pages = std::make_unique<HostPageLock>(buffer.contents, bytes);
        Impl::Buffer resource{};
        resource.obj = buffer;
        resource.pages = std::move(pages);
        resource.residency = options.residency;
        return impl_->register_buffer(std::move(resource));
    }
}

BufferHandle Metal4Runtime::wrap_shared_nocopy(void* page_aligned_ptr, U64 bytes,
                                               std::string_view label, ResidencyGroup residency) {
    @autoreleasepool {
        if (!Impl::valid_resource_residency(residency)) fail("invalid buffer residency group");
        const auto page_size = static_cast<U64>(::getpagesize());
        if (!page_aligned_ptr || reinterpret_cast<std::uintptr_t>(page_aligned_ptr) % page_size ||
            !bytes || bytes % page_size || bytes > impl_->info.max_buffer_bytes)
            fail("no-copy buffer requires a non-null, page-aligned address and length within the device limit");
        auto buffer = [impl_->device newBufferWithBytesNoCopy:page_aligned_ptr length:bytes
                                                     options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked
                                                 deallocator:nil];
        if (!buffer) fail("cannot wrap " + std::to_string(bytes) + " bytes for no-copy buffer '" + std::string(label) + "'");
        if (!label.empty()) buffer.label = ns_text(label);
        Impl::Buffer resource{};
        resource.obj = buffer;
        resource.borrowed = true;
        resource.residency = residency;
        return impl_->register_buffer(std::move(resource));
    }
}

std::span<std::byte> Metal4Runtime::map_shared(BufferSlice slice) const {
    const auto& buffer = impl_->checked_slice(slice);
    if (buffer.obj.storageMode != MTLStorageModeShared || !buffer.obj.contents) fail("buffer is not CPU-mappable shared storage");
    return {static_cast<std::byte*>(buffer.obj.contents) + slice.offset_bytes, slice.size_bytes};
}

TensorHandle Metal4Runtime::make_tensor_view(BufferSlice slice, const TensorView2D& layout) {
    @autoreleasepool {
        auto& buffer = impl_->checked_slice(slice);
        if (buffer.constant_owner) fail("cannot make a tensor view of transient constant storage");
        const auto [width, height] = layout.extents;
        const auto [inner, stride] = layout.strides;
        constexpr U64 max_signed = std::numeric_limits<NSInteger>::max();
        if (!width || !height || inner != 1 || stride < width || width > max_signed ||
            height > max_signed || stride > max_signed)
            fail("invalid 2D tensor extents or element strides");
        if (height - 1 > (max_signed - width) / stride) fail("tensor footprint overflows");
        const U64 elements = (height - 1) * stride + width;
        MTLTensorDataType type;
        U64 element_bytes = 0;
        switch (layout.element) {
        case TensorElement::fp16: type = MTLTensorDataTypeFloat16; element_bytes = 2; break;
        case TensorElement::bf16: type = MTLTensorDataTypeBFloat16; element_bytes = 2; break;
        case TensorElement::fp32: type = MTLTensorDataTypeFloat32; element_bytes = 4; break;
        case TensorElement::int4:
            if (@available(macOS 26.4, *)) {
                if (!impl_->info.supports_int4_tensor_views) fail("device did not accept an int4 tensor view");
                type = MTLTensorDataTypeInt4;
                if (slice.offset_bytes % 128 != 0 || stride % 256 != 0)
                    fail("int4 tensor offset and row stride must be 128-byte aligned (256 elements per stride unit)");
                break;
            }
            fail("int4 tensor views require macOS 26.4 or later");
        default: fail("invalid tensor element type");
        }
        if (element_bytes) {
            if (slice.offset_bytes % element_bytes != 0) fail("tensor byte offset is not element-aligned");
            if (elements > slice.size_bytes / element_bytes) fail("tensor footprint exceeds its buffer slice");
        } else if ((elements + 1) / 2 > slice.size_bytes) {
            fail("int4 tensor footprint exceeds its buffer slice");
        }
        NSError* error = nil;
        auto tensor = create_tensor(buffer.obj, slice.offset_bytes, type, layout, &error);
        if (!tensor) metal_error("create tensor view of buffer " + std::to_string(slice.buffer.id), error);
        const TensorHandle handle{impl_->id_for_handle()};
        const auto group = buffer.residency;
        impl_->tensors.emplace(handle.id, Impl::Tensor{tensor, slice.buffer.id, tensor.gpuResourceID, group});
        ++buffer.view_count;
        if (!tensor.heap) {
            impl_->add_residency(tensor, group);
        }
        return handle;
    }
}

void Metal4Runtime::release_tensor(TensorHandle handle) {
    impl_->reap_completed();
    const auto it = impl_->tensors.find(handle.id);
    if (it == impl_->tensors.end()) fail("invalid tensor handle " + std::to_string(handle.id));
    const auto& tensor = it->second;
    if (tensor.use.batches) fail("cannot release a tensor used by a recording or in-flight batch");
    --impl_->buffers.at(tensor.backing).view_count;
    if (!tensor.obj.heap) {
        impl_->remove_residency(tensor.obj, tensor.residency);
    }
    impl_->tensors.erase(it);
}

void Metal4Runtime::release_buffer(BufferHandle handle) {
    @autoreleasepool {
        impl_->reap_completed();
        const auto& buffer = impl_->buffer(handle);
        if (buffer.constant_owner) fail("transient constants are released with their batch");
        if (buffer.view_count) fail("release a buffer's tensor views before releasing the buffer");
        if (buffer.use.batches) fail("cannot release a buffer used by a recording or in-flight batch");
        const bool borrowed = buffer.borrowed;
        impl_->erase_buffer(handle.id);
        // A residency set can retain its committed allocations. Retire borrowed
        // storage now so the caller can unmap as soon as this function returns.
        if (borrowed) impl_->commit_changes();
    }
}

void Metal4Runtime::commit_residency(bool keep_resident) {
    impl_->reap_completed();
    impl_->commit_changes();
    if (keep_resident && !impl_->keep_resident_base) [impl_->residency_base requestResidency];
    if (!keep_resident && impl_->keep_resident_base) [impl_->residency_base endResidency];
    impl_->keep_resident_base = keep_resident;
}

void Metal4Runtime::begin_batch(std::string_view label, ResidencyGroup residency) {
    @autoreleasepool {
        if (!Impl::valid_batch_residency(residency)) fail("batch residency must be base or mtp");
        if (impl_->active) fail("a batch is already recording");
        impl_->reap_completed();
        Impl::Slot* slot = nullptr;
        for (auto& candidate : impl_->slots) {
            if (!candidate.completion) { slot = &candidate; break; }
            if (!slot || candidate.batch_id < slot->batch_id) slot = &candidate;
        }
        if (slot->completion) {
            slot->completion->join();
            impl_->recycle(*slot);
            impl_->drain_stale_submissions();
        }
        impl_->check_deferred_error();
        if (label != slot->label_key) {
            NSString* name = label.empty() ? nil : ns_text(label);
            slot->label_key = label;
            slot->label = name;
        }
        slot->reusable = false;
        slot->residency = residency;
        slot->pending_barrier = false;
        slot->batch_id = impl_->id_for_handle();
        slot->started = Clock::now();
        slot->commands.label = slot->label;
        [slot->commands beginCommandBufferWithAllocator:slot->allocator];
        if (!impl_->unified_residency) {
            [slot->commands useResidencySet:impl_->residency_for_batch(residency)];
        }
        slot->encoder = [slot->commands computeCommandEncoder];
        if (!slot->encoder) {
            [slot->commands endCommandBuffer];
            [slot->allocator reset];
            fail("cannot create compute command encoder");
        }
        slot->encoder.label = slot->label;
        [slot->encoder setArgumentTable:slot->table];
        impl_->active = slot;
    }
}

BufferSlice Metal4Runtime::upload_constants(std::span<const std::byte> bytes) {
    auto& slot = impl_->recording();
    if (bytes.empty()) fail("cannot upload empty constants");
    constexpr U64 alignment = 256;
    constexpr U64 chunk_bytes = 64 * 1024, arena_bytes = 512 * 1024;
    auto* chunk = slot.constants.empty() ? nullptr : &slot.constants.back();
    U64 offset = chunk ? (chunk->used + alignment - 1) & ~(alignment - 1) : 0;
    if (!chunk || offset > chunk->capacity || bytes.size() > chunk->capacity - offset) {
        const U64 limit = impl_->info.max_buffer_bytes;
        const bool cached = !slot.reusable && !chunk && bytes.size() <= std::min(arena_bytes, limit);
        const U64 capacity = cached ? std::min(arena_bytes, limit) :
                                     std::max<U64>(bytes.size(), std::min(chunk_bytes, limit));
        slot.constants.push_back({{}, nullptr, capacity, 0, cached});
        chunk = &slot.constants.back();
        try {
            // The usual path reuses one shared-residency arena per slot with a fresh
            // handle per batch. Oversized uploads and reusable batches own standalone chunks
            // in the batch's residency group.
            if (cached && slot.constant_arena) {
                Impl::Buffer lease{};
                lease.obj = slot.constant_arena;
                lease.constant_owner = &slot;
                lease.residency = ResidencyGroup::shared;
                chunk->handle = impl_->register_buffer(std::move(lease), true);
            } else {
                const ResidencyGroup const_group = cached ? ResidencyGroup::shared : slot.residency;
                chunk->handle = allocate_buffer(capacity, {Storage::shared, false, const_group}, "Qwen4 batch constants");
            }
        } catch (...) {
            slot.constants.pop_back();
            throw;
        }
        auto& resource = impl_->buffer(chunk->handle);
        resource.constant_owner = &slot;
        if (cached) slot.constant_arena = resource.obj;
        chunk->data = static_cast<std::byte*>(resource.obj.contents);
        offset = 0;
    }
    const BufferSlice slice{chunk->handle, offset, bytes.size()};
    std::memcpy(chunk->data + offset, bytes.data(), bytes.size());
    chunk->used = offset + bytes.size();
    return slice;
}

void Metal4Runtime::dispatch(const Dispatch& command) {
    auto& slot = impl_->recording();
    const auto handle = command.pipeline.id;
    if (!handle || handle > impl_->pipelines.size()) fail("invalid compute pipeline handle " + std::to_string(handle));
    const auto& pipeline = impl_->pipelines[handle - 1];
    const auto grid = command.grid;
    const auto tpg = command.threads_per_group;
    if (!grid.x || !grid.y || !grid.z || !tpg.x || !tpg.y || !tpg.z) fail("dispatch dimensions must be nonzero");
    const auto limit = impl_->max_group_dimensions;
    if (tpg.x > limit.width || tpg.y > limit.height || tpg.z > limit.depth ||
        pipeline.max_threads / tpg.x / tpg.y < tpg.z)
        fail("threads per group exceed the device or pipeline limit");
    if (command.mode != DispatchMode::threads && command.mode != DispatchMode::threadgroups)
        fail("invalid dispatch mode");

    std::uint32_t bound = 0;
    auto claim = [&](std::uint32_t index) {
        if (index >= buffer_slots || (bound & (1u << index)))
            fail("invalid or duplicate buffer/tensor slot " + std::to_string(index));
        bound |= 1u << index;
    };
    std::array<Impl::Use*, buffer_slots> uses;
    std::array<MTLGPUAddress, buffer_slots> addresses;
    std::array<MTLResourceID, buffer_slots> resources;
    std::array<const Impl::Buffer*, buffer_slots> buffer_ptrs;
    for (const auto& binding : command.buffers) {
        claim(binding.index);
        if (!binding.slice.size_bytes) fail("cannot bind an empty buffer slice");
        auto& buffer = impl_->gpu_buffer(binding.slice, slot);
        addresses[binding.index] = buffer.address + binding.slice.offset_bytes;
        uses[binding.index] = &buffer.use;
        buffer_ptrs[binding.index] = &buffer;
    }
    for (const auto& binding : command.tensors) {
        claim(binding.index);
        const auto it = impl_->tensors.find(binding.tensor.id);
        if (it == impl_->tensors.end()) fail("invalid tensor handle " + std::to_string(binding.tensor.id));
        if (!impl_->residency_compatible(it->second.residency, slot.residency))
            fail("tensor " + std::to_string(binding.tensor.id) + " residency group does not match active batch residency");
        resources[binding.index] = it->second.resource;
        uses[binding.index] = &it->second.use;
    }
    std::uint32_t memory = 0;
    U64 memory_bytes = pipeline.static_memory;
    for (const auto& item : command.threadgroup_memory) {
        if (item.index >= threadgroup_slots || (memory & (1u << item.index)) || item.bytes % 16 != 0)
            fail("invalid, duplicate, or unaligned threadgroup memory slot " + std::to_string(item.index));
        memory |= 1u << item.index;
        memory_bytes += item.bytes;
    }
    if (memory_bytes > impl_->max_group_memory) fail("dispatch exceeds device threadgroup memory limit");

    const auto mtl_grid = MTLSizeMake(grid.x, grid.y, grid.z);
    const auto mtl_group = MTLSizeMake(tpg.x, tpg.y, tpg.z);

    if (slot.reusable) {
        Impl::RecordedDispatch rec{handle, pipeline.state, pipeline.supports_icb, mtl_grid, mtl_group,
                                   command.mode, {}, {}, {}, slot.pending_barrier};
        rec.buffers.reserve(command.buffers.size());
        for (const auto& binding : command.buffers) {
            rec.buffers.push_back({binding.index, buffer_ptrs[binding.index]->obj,
                                   binding.slice.offset_bytes, addresses[binding.index]});
        }
        rec.tensors.reserve(command.tensors.size());
        for (const auto& binding : command.tensors) {
            rec.tensors.push_back({binding.index, resources[binding.index]});
        }
        rec.tg_memory.assign(command.threadgroup_memory.begin(), command.threadgroup_memory.end());
        const auto op_index = static_cast<std::uint32_t>(slot.recorded_dispatches.size());
        slot.recorded_dispatches.push_back(std::move(rec));
        try {
            slot.recorded_ops.push_back({Impl::RecordedOp::Kind::dispatch, op_index});
        } catch (...) {
            slot.recorded_dispatches.pop_back();
            throw;
        }
        for (auto mask = bound; mask; mask &= mask - 1) slot.track(*uses[std::countr_zero(mask)]);
        slot.pending_barrier = false;
        slot.encoded_work = true;
        return;
    }

    for (auto mask = bound; mask; mask &= mask - 1) slot.track(*uses[std::countr_zero(mask)]);

    // The encoder snapshots the table on each dispatch. Clear missing slots so
    // previous dispatches (possibly from another batch) don't leak bindings.
    for (auto stale = slot.bound & ~bound; stale; stale &= stale - 1)
        [slot.table setAddress:0 atIndex:std::countr_zero(stale)];
    for (const auto& binding : command.buffers) [slot.table setAddress:addresses[binding.index] atIndex:binding.index];
    for (const auto& binding : command.tensors) [slot.table setResource:resources[binding.index] atBufferIndex:binding.index];
    slot.bound = bound;

    if (slot.pipeline != handle) {
        [slot.encoder setComputePipelineState:pipeline.state];
        slot.pipeline = handle;
    }
    for (auto stale = slot.group_memory & ~memory; stale; stale &= stale - 1)
        [slot.encoder setThreadgroupMemoryLength:0 atIndex:std::countr_zero(stale)];
    for (const auto& item : command.threadgroup_memory)
        [slot.encoder setThreadgroupMemoryLength:item.bytes atIndex:item.index];
    slot.group_memory = memory;

    if (command.mode == DispatchMode::threads) [slot.encoder dispatchThreads:mtl_grid threadsPerThreadgroup:mtl_group];
    else [slot.encoder dispatchThreadgroups:mtl_grid threadsPerThreadgroup:mtl_group];
    slot.encoded_work = true;
}

void Metal4Runtime::copy_buffer(BufferSlice source, BufferSlice destination) {
    auto& slot = impl_->recording();
    auto& src = impl_->gpu_buffer(source, slot);
    auto& dst = impl_->gpu_buffer(destination, slot);
    if (source.size_bytes != destination.size_bytes) fail("buffer copy requires equal-sized slices");
    if (!source.size_bytes) return;
    if (src.obj == dst.obj && source.offset_bytes < destination.offset_bytes + destination.size_bytes &&
                              destination.offset_bytes < source.offset_bytes + source.size_bytes)
        fail("buffer copy slices overlap");
    if (slot.reusable) {
        const auto op_index = static_cast<std::uint32_t>(slot.recorded_copies.size());
        slot.recorded_copies.push_back({src.obj, source.offset_bytes, dst.obj, destination.offset_bytes,
                                        source.size_bytes, slot.pending_barrier});
        try {
            slot.recorded_ops.push_back({Impl::RecordedOp::Kind::copy, op_index});
        } catch (...) {
            slot.recorded_copies.pop_back();
            throw;
        }
        slot.track(src.use);
        slot.track(dst.use);
        slot.pending_barrier = false;
        slot.encoded_work = true;
        return;
    }
    slot.track(src.use);
    slot.track(dst.use);
    [slot.encoder copyFromBuffer:src.obj sourceOffset:source.offset_bytes
                        toBuffer:dst.obj destinationOffset:destination.offset_bytes size:source.size_bytes];
    slot.encoded_work = true;
}

void Metal4Runtime::barrier() {
    auto& slot = impl_->recording();
    if (!slot.encoded_work) return;
    if (slot.reusable) {
        slot.pending_barrier = true;
        return;
    }
    constexpr auto stages = MTLStageDispatch | MTLStageBlit;
    [slot.encoder barrierAfterEncoderStages:stages beforeEncoderStages:stages visibilityOptions:MTL4VisibilityOptionDevice];
}

void Metal4Runtime::cancel_batch() noexcept { impl_->cancel(); }

Submission Metal4Runtime::submit() {
    @autoreleasepool {
        auto& slot = impl_->recording();
        if (slot.reusable) fail("cannot call submit() on a reusable batch (call finish_reusable_batch() instead)");
        impl_->end_recording(slot);
        impl_->commit_changes();
        return impl_->commit_slot(slot, slot.label);
    }
}

Timing Metal4Runtime::wait(Submission submission) {
    @autoreleasepool {
        const auto it = std::find_if(impl_->submissions.begin(), impl_->submissions.end(),
                                     [&](const Impl::PendingSubmission& entry) { return entry.id == submission.id; });
        if (it == impl_->submissions.end())
            fail("invalid or already consumed submission " + std::to_string(submission.id));
        const auto result = it->completion;
        impl_->submissions.erase(it);
        result->join();
        impl_->reap_completed();
        impl_->commit_changes();
        if (result->error) {
            const std::string label = text(result->label);
            metal_error("submission " + std::to_string(submission.id) +
                        (label.empty() ? "" : " ('" + label + "')"), result->error);
        }
        impl_->check_deferred_error();
#ifdef QWEN4_HOST_TIMING
        host_timing::request.window.observe(result->submitted, result->timing.host_submit_to_feedback_ms,
                                            result->timing.gpu_ms.value_or(0.0));
#endif
        return result->timing;
    }
}

EventHandle Metal4Runtime::create_shared_event(std::string_view label) {
    @autoreleasepool {
        id<MTLSharedEvent> event = [impl_->device newSharedEvent];
        if (!event) fail("cannot create shared event");
        if (!label.empty()) event.label = ns_text(label);
        std::lock_guard lock(impl_->events_mutex);
        for (std::uint32_t i = 0; i < impl_->events.size(); ++i) {
            if (!impl_->events[i].active) {
                impl_->events[i].obj = event;
                impl_->events[i].active = true;
                return EventHandle{pack_gen_handle(i, impl_->events[i].generation)};
            }
        }
        const auto index = static_cast<std::uint32_t>(impl_->events.size());
        impl_->events.push_back({event, 1, true});
        return EventHandle{pack_gen_handle(index, 1)};
    }
}

void Metal4Runtime::release_shared_event(EventHandle event) {
    @autoreleasepool {
        const auto low = static_cast<std::uint32_t>(event.id & 0xFFFFFFFFull);
        const auto gen = static_cast<std::uint32_t>(event.id >> 32);
        if (!low) fail("invalid shared event handle " + std::to_string(event.id));
        const auto index = low - 1u;
        id<MTLSharedEvent> released = nil;
        {
            std::lock_guard lock(impl_->events_mutex);
            if (index >= impl_->events.size() || !impl_->events[index].active ||
                impl_->events[index].generation != gen)
                fail("invalid shared event handle " + std::to_string(event.id));
            released = impl_->events[index].obj;
            impl_->events[index].obj = nil;
            impl_->events[index].active = false;
            if (++impl_->events[index].generation == 0) impl_->events[index].generation = 1;
        }
        (void)released;
    }
}

void Metal4Runtime::signal_shared_event(EventHandle event, std::uint64_t value) {
    @autoreleasepool {
        id<MTLSharedEvent> ev = impl_->shared_event(event);
        ev.signaledValue = value;
    }
}

void Metal4Runtime::queue_wait_event(EventHandle event, std::uint64_t value) {
    @autoreleasepool {
        id<MTLSharedEvent> ev = impl_->shared_event(event);
        [impl_->queue waitForEvent:ev value:value];
    }
}

void Metal4Runtime::queue_signal_event(EventHandle event, std::uint64_t value) {
    @autoreleasepool {
        id<MTLSharedEvent> ev = impl_->shared_event(event);
        [impl_->queue signalEvent:ev value:value];
    }
}

void Metal4Runtime::begin_reusable_batch(std::string_view label, ResidencyGroup residency) {
    @autoreleasepool {
        if (!Impl::valid_batch_residency(residency)) fail("batch residency must be base or mtp");
        if (impl_->active) fail("a batch is already recording");
        impl_->reap_completed();
        impl_->check_deferred_error();
        auto rb = std::make_unique<Impl::ReusableBatch>();
        rb->slot.reusable = true;
        rb->slot.residency = residency;
        rb->slot.batch_id = impl_->id_for_handle();
        rb->slot.started = Clock::now();
        rb->slot.label_key = label;
        rb->slot.label = label.empty() ? nil : ns_text(label);
        impl_->pending_reusable = std::move(rb);
        impl_->active = &impl_->pending_reusable->slot;
    }
}

ReusableBatchHandle Metal4Runtime::finish_reusable_batch() {
    @autoreleasepool {
        if (!impl_->active || !impl_->active->reusable || !impl_->pending_reusable)
            fail("no active reusable batch (call begin_reusable_batch first)");
        auto rb = std::move(impl_->pending_reusable);
        impl_->active = nullptr;

        try {
            auto& slot = rb->slot;
            std::uint32_t icb_count = 0;
            bool used_groups = false;
            bool used_threads = false;
            std::uint32_t max_buf_count = 0;
            std::uint32_t max_tg_count = 0;

            for (const auto& op : slot.recorded_ops) {
                if (op.kind != Impl::RecordedOp::Kind::dispatch) continue;
                const auto& d = slot.recorded_dispatches[op.index];
                if (!d.tensors.empty() || !d.supports_icb) continue;
                ++icb_count;
                if (d.mode == DispatchMode::threads) used_threads = true;
                else used_groups = true;
                for (const auto& b : d.buffers) max_buf_count = std::max(max_buf_count, b.index + 1u);
                for (const auto& tg : d.tg_memory) max_tg_count = std::max(max_tg_count, tg.index + 1u);
            }

            if (icb_count > 0) {
                auto desc = [MTLIndirectCommandBufferDescriptor new];
                MTLIndirectCommandType types = 0;
                if (used_groups) types |= MTLIndirectCommandTypeConcurrentDispatch;
                if (used_threads) types |= MTLIndirectCommandTypeConcurrentDispatchThreads;
                desc.commandTypes = types;
                desc.inheritPipelineState = NO;
                desc.inheritBuffers = NO;
                desc.maxKernelBufferBindCount = max_buf_count;
                desc.maxKernelThreadgroupMemoryBindCount = max_tg_count;
                rb->icb = [impl_->device newIndirectCommandBufferWithDescriptor:desc
                                                                maxCommandCount:icb_count
                                                                        options:MTLResourceStorageModeShared |
                                                                                MTLResourceHazardTrackingModeUntracked];
                if (rb->icb && slot.label) rb->icb.label = slot.label;
            }

            std::uint32_t icb_cursor = 0;
            for (const auto& op : slot.recorded_ops) {
                if (op.kind == Impl::RecordedOp::Kind::copy) {
                    auto& c = slot.recorded_copies[op.index];
                    const bool bar = c.barrier_before;
                    const auto idx = static_cast<std::uint32_t>(rb->copies.size());
                    rb->copies.push_back(std::move(c));
                    rb->segments.push_back({Impl::ReusableBatch::Segment::Kind::copy, bar, idx, 1});
                    continue;
                }
                auto& d = slot.recorded_dispatches[op.index];
                const bool use_icb = rb->icb != nil && d.tensors.empty() && d.supports_icb;
                if (use_icb) {
                    const std::uint32_t cmd_idx = icb_cursor++;
                    id<MTLIndirectComputeCommand> cmd = [rb->icb indirectComputeCommandAtIndex:cmd_idx];
                    [cmd setComputePipelineState:d.pipeline];
                    if (!rb->first_icb_pipeline) rb->first_icb_pipeline = d.pipeline;
                    for (const auto& b : d.buffers) {
                        [cmd setKernelBuffer:b.buffer offset:b.offset atIndex:b.index];
                    }
                    for (const auto& tg : d.tg_memory) {
                        [cmd setThreadgroupMemoryLength:tg.bytes atIndex:tg.index];
                    }
                    const bool continue_range = !rb->segments.empty() &&
                        rb->segments.back().kind == Impl::ReusableBatch::Segment::Kind::icb_range;
                    if (continue_range) {
                        if (d.barrier_before) [cmd setBarrier];
                        ++rb->segments.back().count;
                    } else {
                        rb->segments.push_back({Impl::ReusableBatch::Segment::Kind::icb_range,
                                                d.barrier_before, cmd_idx, 1});
                    }
                    if (d.mode == DispatchMode::threads) {
                        [cmd concurrentDispatchThreads:d.grid threadsPerThreadgroup:d.tpg];
                    } else {
                        [cmd concurrentDispatchThreadgroups:d.grid threadsPerThreadgroup:d.tpg];
                    }
                } else {
                    const bool bar = d.barrier_before;
                    const auto idx = static_cast<std::uint32_t>(rb->direct_dispatches.size());
                    rb->direct_dispatches.push_back(std::move(d));
                    rb->segments.push_back({Impl::ReusableBatch::Segment::Kind::direct_dispatch, bar, idx, 1});
                }
            }

            slot.recorded_dispatches.clear();
            slot.recorded_dispatches.shrink_to_fit();
            slot.recorded_copies.clear();
            slot.recorded_copies.shrink_to_fit();
            slot.recorded_ops.clear();
            slot.recorded_ops.shrink_to_fit();

            if (rb->icb) {
                impl_->add_residency(rb->icb, rb->slot.residency);
            }
            impl_->commit_changes();

            for (std::uint32_t i = 0; i < impl_->reusable_batches.size(); ++i) {
                if (!impl_->reusable_batches[i].active) {
                    impl_->reusable_batches[i].batch = std::move(rb);
                    impl_->reusable_batches[i].active = true;
                    return ReusableBatchHandle{pack_gen_handle(i, impl_->reusable_batches[i].generation)};
                }
            }
            const auto index = static_cast<std::uint32_t>(impl_->reusable_batches.size());
            impl_->reusable_batches.push_back({std::move(rb), 1, true});
            return ReusableBatchHandle{pack_gen_handle(index, 1)};
        } catch (...) {
            impl_->teardown_reusable(*rb);
            impl_->commit_changes();
            throw;
        }
    }
}

Submission Metal4Runtime::submit_reusable(ReusableBatchHandle batch,
                                          std::optional<std::pair<EventHandle, std::uint64_t>> wait_event) {
    @autoreleasepool {
        auto& entry = impl_->reusable_entry(batch);
        auto& rb = *entry.batch;
        id<MTLSharedEvent> wait_ev = nil;
        U64 wait_val = 0;
        if (wait_event) {
            wait_ev = impl_->shared_event(wait_event->first);
            wait_val = wait_event->second;
        }
        impl_->reap_completed();

        Impl::Slot* slot = nullptr;
        for (auto& candidate : impl_->slots) {
            if (&candidate == impl_->active) continue;
            if (!candidate.completion) { slot = &candidate; break; }
            if (!slot || candidate.batch_id < slot->batch_id) slot = &candidate;
        }
        if (!slot) fail("cannot submit a reusable batch while all command allocators are actively recording");
        if (slot->completion) {
            slot->completion->join();
            impl_->recycle(*slot);
            impl_->drain_stale_submissions();
        }
        impl_->check_deferred_error();
        impl_->commit_changes();

        slot->reusable = false;
        slot->residency = rb.slot.residency;
        slot->pending_barrier = false;
        slot->batch_id = impl_->id_for_handle();
        slot->started = Clock::now();
        slot->commands.label = rb.slot.label;
        [slot->commands beginCommandBufferWithAllocator:slot->allocator];
        if (!impl_->unified_residency) {
            [slot->commands useResidencySet:impl_->residency_for_batch(rb.slot.residency)];
        }
        auto encoder = [slot->commands computeCommandEncoder];
        if (!encoder) {
            [slot->commands endCommandBuffer];
            [slot->allocator reset];
            fail("cannot create compute command encoder");
        }
        encoder.label = rb.slot.label;
        if (!rb.segments.empty()) {
            constexpr auto stages = MTLStageDispatch | MTLStageBlit;
            // Ensure visibility of prior work committed to the same queue
            // (e.g., Batch A -> Batch B overlap without an intervening host wait).
            [encoder barrierAfterQueueStages:stages beforeStages:stages
                           visibilityOptions:MTL4VisibilityOptionDevice];
            bool table_bound = false;
            bool pso_initialized = false;
            U64 current_pipeline = 0;
            for (const auto& seg : rb.segments) {
                if (seg.barrier_before) {
                    [encoder barrierAfterEncoderStages:stages beforeEncoderStages:stages
                                     visibilityOptions:MTL4VisibilityOptionDevice];
                }
                switch (seg.kind) {
                case Impl::ReusableBatch::Segment::Kind::icb_range:
                    if (!pso_initialized) {
                        [encoder setComputePipelineState:rb.first_icb_pipeline];
                        pso_initialized = true;
                    }
                    [encoder executeCommandsInBuffer:rb.icb withRange:NSMakeRange(seg.offset, seg.count)];
                    current_pipeline = 0;
                    break;
                case Impl::ReusableBatch::Segment::Kind::direct_dispatch: {
                    const auto& d = rb.direct_dispatches[seg.offset];
                    if (!table_bound) {
                        [encoder setArgumentTable:slot->table];
                        table_bound = true;
                    }
                    std::uint32_t bound = 0;
                    for (const auto& b : d.buffers) {
                        [slot->table setAddress:b.address atIndex:b.index];
                        bound |= 1u << b.index;
                    }
                    for (const auto& t : d.tensors) {
                        [slot->table setResource:t.resource atBufferIndex:t.index];
                        bound |= 1u << t.index;
                    }
                    for (auto stale = slot->bound & ~bound; stale; stale &= stale - 1)
                        [slot->table setAddress:0 atIndex:std::countr_zero(stale)];
                    slot->bound = bound;
                    if (current_pipeline != d.pipeline_id) {
                        [encoder setComputePipelineState:d.pipeline];
                        current_pipeline = d.pipeline_id;
                        pso_initialized = true;
                    }
                    std::uint32_t mem = 0;
                    for (const auto& tg : d.tg_memory) {
                        [encoder setThreadgroupMemoryLength:tg.bytes atIndex:tg.index];
                        mem |= 1u << tg.index;
                    }
                    for (auto stale = slot->group_memory & ~mem; stale; stale &= stale - 1)
                        [encoder setThreadgroupMemoryLength:0 atIndex:std::countr_zero(stale)];
                    slot->group_memory = mem;
                    if (d.mode == DispatchMode::threads)
                        [encoder dispatchThreads:d.grid threadsPerThreadgroup:d.tpg];
                    else
                        [encoder dispatchThreadgroups:d.grid threadsPerThreadgroup:d.tpg];
                    break;
                }
                case Impl::ReusableBatch::Segment::Kind::copy: {
                    const auto& c = rb.copies[seg.offset];
                    [encoder copyFromBuffer:c.src sourceOffset:c.src_offset
                                   toBuffer:c.dst destinationOffset:c.dst_offset size:c.size];
                    break;
                }
                }
            }
        }
        [encoder endEncoding];
        [slot->commands endCommandBuffer];
        return impl_->commit_slot(*slot, rb.slot.label, wait_ev, wait_val, &rb);
    }
}

void Metal4Runtime::release_reusable_batch(ReusableBatchHandle batch) {
    @autoreleasepool {
        auto& entry = impl_->reusable_entry(batch);
        auto rb = std::move(entry.batch);
        entry.active = false;
        if (++entry.generation == 0) entry.generation = 1;
        impl_->teardown_reusable(*rb);
        impl_->reap_completed();
        impl_->commit_changes();
    }
}

} // namespace qwen4::metal4

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace qwen4::metal4 {

class BufferAllocationError : public std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct DeviceInfo {
    std::string name;
    std::uint64_t registry_id;
    std::uint64_t recommended_working_set_bytes;
    std::uint64_t max_buffer_bytes;
    bool unified_memory;
    bool supports_metal4;
    bool supports_mpp_matmul; // Usable MPP pipeline, not proof of hardware accelerator selection.
    bool supports_int4_tensor_views;
};

struct RuntimeOptions {
    std::optional<std::uint64_t> device_registry_id; // None: system default.
    std::uint64_t static_heap_bytes = 0; // Optional private, resident MTLHeap weight arena.
    std::uint32_t max_in_flight = 3;
};

// IDs are local to one runtime; zero is invalid. Buffers/tensors are owned by
// the runtime until explicitly released; pipelines live until runtime teardown.
struct BufferHandle { std::uint64_t id = 0; };
struct TensorHandle { std::uint64_t id = 0; };
struct PipelineHandle { std::uint64_t id = 0; };
struct Submission { std::uint64_t id = 0; };
struct EventHandle { std::uint64_t id = 0; };
struct ReusableBatchHandle { std::uint64_t id = 0; };
struct BufferSlice {
    BufferHandle buffer;
    std::uint64_t offset_bytes;
    std::uint64_t size_bytes;
};

enum class Storage { shared, private_gpu, static_heap };
enum class ResidencyGroup : std::uint8_t { base = 0, mtp = 1, shared = 2 };
struct BufferOptions {
    Storage storage = Storage::shared;
    bool pin_host_pages = false; // Shared only; fail if host page locking cannot be honored.
    ResidencyGroup residency = ResidencyGroup::base;
};

struct Grid {
    std::uint32_t x = 1, y = 1, z = 1;
};
enum class DispatchMode { threads, threadgroups };
struct PipelineInfo {
    PipelineHandle handle;
    std::uint32_t thread_execution_width;
    std::uint32_t max_threads_per_threadgroup;
};

// MPP kernels may use either inline tensors (buffer GPU address bindings) or
// tensor handles (MTLTensor resource ID bindings). These views are 2D; dimension
// 0 is the innermost dimension. int4 views require macOS 26.4+ and SDK alignment.
enum class TensorElement { fp16, bf16, fp32, int4 };
struct TensorView2D {
    TensorElement element;
    std::array<std::uint64_t, 2> extents;
    std::array<std::uint64_t, 2> strides; // Elements, inner stride must be one.
};
struct BufferBinding {
    std::uint32_t index;
    BufferSlice slice;
};
struct TensorBinding {
    std::uint32_t index; // Same argument-table slot namespace as buffer bindings (0..30).
    TensorHandle tensor;
};
struct ThreadgroupMemory {
    std::uint32_t index;
    std::uint32_t bytes; // Multiple of 16.
};
struct Dispatch {
    PipelineHandle pipeline;
    Grid grid;
    Grid threads_per_group;
    DispatchMode mode = DispatchMode::threadgroups;
    std::span<const BufferBinding> buffers{};
    std::span<const TensorBinding> tensors{};
    std::span<const ThreadgroupMemory> threadgroup_memory{};
};

struct Timing {
    double host_encode_ms;
    double host_submit_to_feedback_ms;
    std::optional<double> gpu_ms; // MTL4 commit feedback end minus start when available.
};

struct ShaderCompileOptions {
    std::filesystem::path source_dir = "shaders";
    std::filesystem::path project_include_dir = "include";
    bool fast_math = false;
};

// Single recording thread; errors are exceptions. ObjC++ implementation owns
// MTL4Compiler, MTL4CommandQueue and per-in-flight allocators/buffers/encoders,
// argument tables and constant storage. Uses MTLResidencySet (no MTL4-prefixed
// type in the SDK), including the heap and standalone/tensor allocations.
class Metal4Runtime {
public:
    explicit Metal4Runtime(const RuntimeOptions& options = {});
    ~Metal4Runtime(); // Drain the queue before destroying allocations.
    Metal4Runtime(const Metal4Runtime&) = delete;
    Metal4Runtime& operator=(const Metal4Runtime&) = delete;

    [[nodiscard]] const DeviceInfo& device_info() const noexcept;
    [[nodiscard]] std::uint64_t current_allocated_bytes() const noexcept; // Device-wide Metal accounting.
    [[nodiscard]] std::uint64_t residency_bytes(ResidencyGroup group) const noexcept;
    [[nodiscard]] bool unified_residency() const noexcept;
    // Unified mode keeps base, MTP, and shared allocations in one queue-attached
    // residency set (zero per-CB switching overhead). Disable only when base + MTP
    // exceeds recommended_working_set_bytes to fall back to per-CB dual sets.
    void set_unified_residency(bool enabled);

    // Compile source at runtime with MTLLanguageVersion4_0. Resolve project-local
    // includes (e.g. qwen4/shader_types.h); preserve Metal/MPP system includes.
    // Materialize requested compute functions; missing/duplicate names are errors.
    // A fast subset must belong to this call. Other kernels in the same file
    // keep safe arithmetic and precise functions. Global fast_math is exclusive.
    void compile_shaders(std::span<const std::string_view> entry_points,
                         const ShaderCompileOptions& options = {},
                         std::span<const std::string_view> fast_subset = {});
    [[nodiscard]] PipelineInfo pipeline(std::string_view entry_point) const;

    [[nodiscard]] BufferHandle allocate_buffer(std::uint64_t bytes, const BufferOptions& options = {},
                                               std::string_view label = {});
    // Wrap caller-owned memory. Address and length must be VM-page aligned,
    // including any tail padding. Keep the mapping alive until release_buffer
    // returns (or runtime teardown); Metal will not unmap it. Only use writable
    // mappings for CPU or GPU writes.
    [[nodiscard]] BufferHandle wrap_shared_nocopy(void* page_aligned_ptr, std::uint64_t bytes,
                                                  std::string_view label = {},
                                                  ResidencyGroup residency = ResidencyGroup::base);
    [[nodiscard]] std::span<std::byte> map_shared(BufferSlice slice) const;
    [[nodiscard]] TensorHandle make_tensor_view(BufferSlice slice, const TensorView2D& layout);
    // No releases while recording/in flight against the resource. Release views
    // before their backing buffer. Heap allocations need not be reusable until teardown.
    void release_tensor(TensorHandle tensor);
    void release_buffer(BufferHandle buffer);
    // Commit pending changes and optionally request residency outside GPU submissions.
    void commit_residency(bool keep_resident = false);

    void begin_batch(std::string_view label = {},
                     ResidencyGroup residency = ResidencyGroup::base); // Wait for a free allocator if necessary.
    // Copies now into transient resident shared storage, valid through this batch's completion.
    [[nodiscard]] BufferSlice upload_constants(std::span<const std::byte> bytes);
    void dispatch(const Dispatch& command);
    void copy_buffer(BufferSlice source, BufferSlice destination); // Equal sizes, no overlap.
    // Within the batch use a dispatch/blit encoder barrier; between dependent
    // batches the caller must wait for the producer before recording the consumer.
    void barrier();
    void cancel_batch() noexcept; // Discard unsubmitted recording.
    [[nodiscard]] Submission submit();
    [[nodiscard]] Timing wait(Submission submission); // Consume completion; propagate GPU errors.

    // Shared events for host<->GPU and cross-batch synchronization (P1.1).
    [[nodiscard]] EventHandle create_shared_event(std::string_view label = {});
    void release_shared_event(EventHandle event);
    // Thread-safe: may be called from background I/O threads (e.g. Engram prefetch pool).
    void signal_shared_event(EventHandle event, std::uint64_t value);
    void queue_wait_event(EventHandle event, std::uint64_t value);
    void queue_signal_event(EventHandle event, std::uint64_t value);

    // Reusable pre-encoded batches (P1.2). Record with upload_constants/dispatch/
    // copy_buffer/barrier as usual, then call finish_reusable_batch() (or cancel_batch()
    // to abort). Backing command storage, constants, and resource references remain
    // alive until release_reusable_batch() and may be submitted repeatedly with
    // minimal CPU overhead and zero hash-map lookups per commit.
    void begin_reusable_batch(std::string_view label = {},
                              ResidencyGroup residency = ResidencyGroup::base);
    [[nodiscard]] ReusableBatchHandle finish_reusable_batch();
    [[nodiscard]] Submission submit_reusable(
        ReusableBatchHandle batch,
        std::optional<std::pair<EventHandle, std::uint64_t>> wait_event = std::nullopt);
    void release_reusable_batch(ReusableBatchHandle batch);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace qwen4::metal4

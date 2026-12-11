#include "qwen4/config.hpp"
#include "packer_destination.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <tuple>
#include <variant>
#include <vector>

#include <arm_neon.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {
namespace fs = std::filesystem;
using namespace qwen4;
using namespace format;
using namespace std::string_view_literals;
using U64 = std::uint64_t;
using Shape = std::vector<U64>;
using Half = _Float16;
static_assert(std::endian::native == std::endian::little && sizeof(Half) == 2 && sizeof(off_t) == 8);

// Exact DFlash2 architecture constants (models/Qwen4-35B-A3B-DFlash2/config.json).
constexpr U64 kHiddenSize = 2048;
constexpr U64 kIntermediateSize = 6144;
constexpr U64 kNumLayers = 5;
constexpr U64 kNumAttentionHeads = 16;
constexpr U64 kNumKVHeads = 2;
constexpr U64 kHeadDim = 128;
constexpr U64 kVocabSize = 248320;
constexpr U64 kNumTargetTaps = 5; // layers [19, 23, 27, 31, 35]
constexpr U64 kFcInDim = kNumTargetTaps * kHiddenSize; // 10240
constexpr U64 kConvKernelSize = 2;
constexpr U64 kConvGroupSize = 16;
constexpr U64 kConvGroups = kHiddenSize / kConvGroupSize; // 128
constexpr U64 kConvProjOut = 2 * kConvKernelSize * kConvGroups; // 512
constexpr U64 kSelectorRank = 256;

constexpr float kFp16Max = 65504.0f;
constexpr U64 kVmAlignment = 16 * 1024;
static_assert(kVmAlignment % q4m5_tensor_alignment == 0);

[[noreturn]] void fail(const std::string& message) { throw std::runtime_error(message); }
[[noreturn]] void io_error(const char* op, const fs::path& path) {
    const int error = errno;
    throw std::system_error(error, std::generic_category(), std::string(op) + " " + path.string());
}

U64 product(const Shape& dims) {
    U64 size = 1;
    for (const auto n : dims) {
        if (!n || size > std::numeric_limits<U64>::max() / n) fail("invalid tensor shape or size overflow");
        size *= n;
    }
    return size;
}

template <class T>
T load_unaligned(const char* p) {
    T value;
    std::memcpy(&value, p, sizeof(T));
    return value;
}

struct Json {
    struct Number {
        std::string_view text;
    };
    using Object = std::map<std::string, Json, std::less<>>;
    using Array = std::vector<Json>;
    std::variant<std::nullptr_t, bool, Number, std::string, Array, Object> value;

    const Json& at(std::string_view key) const {
        const auto& obj = std::get<Object>(value);
        const auto it = obj.find(key);
        if (it == obj.end()) fail("missing JSON key: " + std::string(key));
        return it->second;
    }
    U64 uint() const {
        const auto text = std::get<Number>(value).text;
        U64 result = 0;
        const auto [end, err] = std::from_chars(text.data(), text.data() + text.size(), result);
        if (err != std::errc{} || end != text.data() + text.size()) fail("expected unsigned JSON integer");
        return result;
    }
    const std::string& str() const { return std::get<std::string>(value); }
};

class JsonParser {
public:
    JsonParser(std::string_view text, const fs::path& path) : text_(text), path_(path) {}
    Json parse() {
        auto val = parse_value(0);
        space();
        if (pos_ != text_.size()) error();
        return val;
    }

private:
    std::string_view text_;
    const fs::path& path_;
    std::size_t pos_ = 0;

    [[noreturn]] void error() const {
        fail(path_.string() + ": invalid JSON at byte " + std::to_string(pos_));
    }
    char peek() const { return pos_ < text_.size() ? text_[pos_] : '\0'; }
    void space() {
        while (peek() && " \t\r\n"sv.find(peek()) != text_.npos) ++pos_;
    }
    bool take(char c) {
        if (peek() != c) return false;
        ++pos_;
        return true;
    }
    void require(char c) {
        if (!take(c)) error();
    }
    void literal(std::string_view word) {
        if (!text_.substr(pos_).starts_with(word)) error();
        pos_ += word.size();
    }
    unsigned hex4() {
        unsigned n = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = peek();
            if (c >= '0' && c <= '9') n = 16 * n + static_cast<unsigned>(c - '0');
            else if (c >= 'a' && c <= 'f') n = 16 * n + 10 + static_cast<unsigned>(c - 'a');
            else if (c >= 'A' && c <= 'F') n = 16 * n + 10 + static_cast<unsigned>(c - 'A');
            else error();
            ++pos_;
        }
        return n;
    }
    std::string string() {
        require('"');
        std::string s;
        while (!take('"')) {
            const auto c = static_cast<unsigned char>(peek());
            if (c < 32) error();
            ++pos_;
            if (c != '\\') {
                s.push_back(static_cast<char>(c));
                continue;
            }
            const auto escaped = peek();
            if (!escaped) error();
            ++pos_;
            switch (escaped) {
            case '"':
            case '\\':
            case '/': s.push_back(escaped); break;
            case 'b': s.push_back('\b'); break;
            case 'f': s.push_back('\f'); break;
            case 'n': s.push_back('\n'); break;
            case 'r': s.push_back('\r'); break;
            case 't': s.push_back('\t'); break;
            case 'u': {
                auto cp = hex4();
                if (cp >= 0xD800 && cp <= 0xDBFF) {
                    literal("\\u");
                    const auto low = hex4();
                    if (low < 0xDC00 || low > 0xDFFF) error();
                    cp = 0x10000 + ((cp - 0xD800) << 10) + low - 0xDC00;
                } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                    error();
                }
                if (cp < 0x80) {
                    s.push_back(static_cast<char>(cp));
                } else {
                    const unsigned tails = cp < 0x800 ? 1 : cp < 0x10000 ? 2 : 3;
                    constexpr unsigned lead[] = {0, 0xC0, 0xE0, 0xF0};
                    s.push_back(static_cast<char>(lead[tails] | (cp >> (6 * tails))));
                    for (unsigned i = tails; i-- > 0;)
                        s.push_back(static_cast<char>(0x80 | ((cp >> (6 * i)) & 0x3F)));
                }
                break;
            }
            default: error();
            }
        }
        return s;
    }
    static bool digit(char c) { return c >= '0' && c <= '9'; }
    void digits() {
        if (!digit(peek())) error();
        do {
            ++pos_;
        } while (digit(peek()));
    }
    Json parse_value(unsigned depth) {
        if (depth > 64) error();
        space();
        if (take('{')) {
            Json::Object obj;
            space();
            if (!take('}')) {
                do {
                    space();
                    auto key = string();
                    space();
                    require(':');
                    if (!obj.emplace(std::move(key), parse_value(depth + 1)).second) error();
                    space();
                } while (take(','));
                require('}');
            }
            return {std::move(obj)};
        }
        if (take('[')) {
            Json::Array arr;
            space();
            if (!take(']')) {
                do {
                    arr.push_back(parse_value(depth + 1));
                    space();
                } while (take(','));
                require(']');
            }
            return {std::move(arr)};
        }
        if (peek() == '"') return {string()};
        if (peek() == 't') {
            literal("true");
            return {true};
        }
        if (peek() == 'f') {
            literal("false");
            return {false};
        }
        if (peek() == 'n') {
            literal("null");
            return {nullptr};
        }
        const auto start = pos_;
        take('-');
        if (!take('0')) digits();
        if (take('.')) digits();
        if (take('e') || take('E')) {
            if (!take('+')) take('-');
            digits();
        }
        return {Json::Number{text_.substr(start, pos_ - start)}};
    }
};

class InputFile {
public:
    explicit InputFile(const fs::path& path) : path(path) {
        if ((fd = open(path.c_str(), O_RDONLY | O_CLOEXEC)) < 0) io_error("open", path);
        struct stat st{};
        if (fstat(fd, &st) < 0) {
            const int error = errno;
            close(fd);
            errno = error;
            io_error("fstat", path);
        }
        if (!S_ISREG(st.st_mode) || st.st_size <= 0) {
            close(fd);
            fail("expected a nonempty regular file: " + path.string());
        }
        size = static_cast<U64>(st.st_size);
    }
    ~InputFile() { close(fd); }
    InputFile(const InputFile&) = delete;
    InputFile& operator=(const InputFile&) = delete;
    fs::path path;
    int fd;
    U64 size;
};

class Mapping {
public:
    Mapping(const InputFile& file, U64 start, U64 length) : start(start) {
        if (start > file.size || !length || length > file.size - start)
            fail("mapping outside file: " + file.path.string());
        static const U64 page = [] {
            const auto size = sysconf(_SC_PAGESIZE);
            if (size <= 0) fail("cannot determine VM page size");
            return static_cast<U64>(size);
        }();
        const auto delta = start % page;
        bytes_ = static_cast<std::size_t>(length + delta);
        void* data = mmap(nullptr, bytes_, PROT_READ, MAP_PRIVATE, file.fd, static_cast<off_t>(start - delta));
        if (data == MAP_FAILED) io_error("mmap", file.path);
        base_ = static_cast<const char*>(data);
        data_ = base_ + delta;
    }
    ~Mapping() { munmap(const_cast<char*>(base_), bytes_); }
    Mapping(const Mapping&) = delete;
    Mapping& operator=(const Mapping&) = delete;
    const char* at(U64 offset) const { return data_ + (offset - start); }
    const U64 start;

private:
    const char* base_;
    const char* data_;
    std::size_t bytes_;
};

class AtomicOutputFile {
public:
    explicit AtomicOutputFile(const packer::Destination& destination)
        : destination_(destination),
          tmp_path_(destination.path().string() + ".tmp." + std::to_string(getpid())) {
        if (destination.path().has_parent_path()) fs::create_directories(destination.path().parent_path());
        if ((fd_ = open(tmp_path_.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0666)) < 0)
            io_error("create", tmp_path_);
#ifdef F_NOCACHE
        (void)fcntl(fd_, F_NOCACHE, 1);
#endif
    }
    ~AtomicOutputFile() {
        if (fd_ >= 0) close(fd_);
        if (!committed_) unlink(tmp_path_.c_str());
    }
    AtomicOutputFile(const AtomicOutputFile&) = delete;
    AtomicOutputFile& operator=(const AtomicOutputFile&) = delete;

    void write(U64 offset, const void* data, std::size_t bytes) const {
        const auto* p = static_cast<const char*>(data);
        while (bytes) {
            const auto n = pwrite(fd_, p, bytes, static_cast<off_t>(offset));
            if (n < 0 && errno == EINTR) continue;
            if (n < 0) io_error("pwrite", tmp_path_);
            if (n == 0) fail("short write: " + tmp_path_.string());
            bytes -= static_cast<std::size_t>(n);
            offset += static_cast<U64>(n);
            p += n;
        }
    }

    void commit(U64 expected_bytes) {
        if (fsync(fd_) < 0) io_error("fsync", tmp_path_);
        struct stat st{};
        if (fstat(fd_, &st) < 0) io_error("fstat", tmp_path_);
        if (static_cast<U64>(st.st_size) != expected_bytes)
            fail("unexpected output size: got " + std::to_string(st.st_size) + ", expected " +
                 std::to_string(expected_bytes));
        const int fd = fd_;
        fd_ = -1;
        if (close(fd) < 0) io_error("close", tmp_path_);
        destination_.publish(tmp_path_);
        committed_ = true;
    }

private:
    const packer::Destination& destination_;
    fs::path tmp_path_;
    int fd_ = -1;
    bool committed_ = false;
};

struct SourceTensor {
    Shape shape;
    std::string dtype;
    U64 begin = 0;
    U64 end = 0;
};

std::map<std::string, SourceTensor, std::less<>> read_safetensors_catalog(const InputFile& file) {
    if (file.size < sizeof(U64) + 2) fail("safetensors file too small: " + file.path.string());
    const Mapping prefix(file, 0, sizeof(U64));
    const auto header_bytes = load_unaligned<U64>(prefix.at(0));
    if (header_bytes < 2 || header_bytes > 100'000'000 || header_bytes > file.size - sizeof(U64))
        fail("invalid safetensors header length: " + file.path.string());
    const auto data_start = sizeof(U64) + header_bytes;
    const Mapping hdr_map(file, sizeof(U64), header_bytes);
    const auto root = JsonParser({hdr_map.at(sizeof(U64)), static_cast<std::size_t>(header_bytes)}, file.path).parse();

    std::map<std::string, SourceTensor, std::less<>> out;
    std::vector<std::pair<U64, U64>> extents;
    for (const auto& [key, entry] : std::get<Json::Object>(root.value)) {
        if (key == "__metadata__") continue;
        const auto& offsets = std::get<Json::Array>(entry.at("data_offsets").value);
        if (offsets.size() != 2) fail("invalid safetensors data_offsets for " + key);
        const auto start = offsets[0].uint();
        const auto end = offsets[1].uint();
        if (start >= end || end > file.size - data_start)
            fail("safetensors range outside file for " + key);
        Shape shape;
        for (const auto& dim : std::get<Json::Array>(entry.at("shape").value)) shape.push_back(dim.uint());
        if (shape.empty() || shape.size() > max_tensor_rank) fail("invalid tensor rank for " + key);
        extents.emplace_back(start, end);
        out.emplace(key, SourceTensor{std::move(shape), entry.at("dtype").str(), data_start + start, data_start + end});
    }
    std::sort(extents.begin(), extents.end());
    for (std::size_t i = 1; i < extents.size(); ++i) {
        if (extents[i].first < extents[i - 1].second)
            fail("overlapping safetensors payloads in " + file.path.string());
    }
    return out;
}

enum class PackMode { Q4, F16 };

struct DFlash2Job {
    std::string name;
    Shape shape;
    DType dtype;
    bool cpu_only = false; // Placed at the very end so GPU maps only the compact prefix.
    const SourceTensor* src = nullptr;
    U64 offset = 0;

    U64 bytes() const {
        const auto values = product(shape);
        const auto k = shape.back();
        switch (dtype) {
        case DType::FP16: return values * sizeof(Half);
        case DType::Q4_G64:
            if (k % q4_g64_elements) fail("Q4_G64 last dimension not multiple of 64: " + name);
            return (values / k) * q4_g64_row_bytes(k);
        default: fail("unsupported output dtype for " + name);
        }
    }
};

std::vector<DFlash2Job> build_dflash2_jobs(const std::map<std::string, SourceTensor, std::less<>>& catalog,
                                           PackMode mode) {
    const DType linear_dtype = (mode == PackMode::Q4) ? DType::Q4_G64 : DType::FP16;
    std::vector<DFlash2Job> jobs;
    jobs.reserve(81);

    auto add = [&](std::string name, Shape shape, DType dtype, bool cpu_only = false) {
        const auto it = catalog.find(name);
        if (it == catalog.end()) fail("missing expected DFlash2 tensor: " + name);
        const auto& t = it->second;
        if (t.dtype != "BF16") fail("expected BF16 tensor for " + name + ", got " + t.dtype);
        if (t.shape != shape) fail("unexpected shape for " + name);
        const auto expected_bytes = product(shape) * 2;
        if (t.end - t.begin != expected_bytes) fail("unexpected byte length for " + name);
        jobs.push_back({std::move(name), std::move(shape), dtype, cpu_only, &t, 0});
    };

    // Top-level GPU tensors (4 tensors)
    add("fc.weight", {kHiddenSize, kFcInDim}, linear_dtype);
    add("hidden_norm.weight", {kHiddenSize}, DType::FP16);
    add("norm.weight", {kHiddenSize}, DType::FP16);
    add("candidate_selector.hidden_projection.weight", {kSelectorRank, kHiddenSize}, DType::FP16);

    // 5 DFlash2 decoder layers (5 x 15 = 75 GPU tensors)
    for (U64 l = 0; l < kNumLayers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        add(p + "input_layernorm.weight", {kHiddenSize}, DType::FP16);
        add(p + "post_attention_layernorm.weight", {kHiddenSize}, DType::FP16);

        add(p + "attention_conv.base_kernel", {2, kConvKernelSize, kHiddenSize}, DType::FP16);
        add(p + "attention_conv.kernel_projection.weight", {kConvProjOut, kHiddenSize}, linear_dtype);

        add(p + "self_attn.q_proj.weight", {kNumAttentionHeads * kHeadDim, kHiddenSize}, linear_dtype);
        add(p + "self_attn.k_proj.weight", {kNumKVHeads * kHeadDim, kHiddenSize}, linear_dtype);
        add(p + "self_attn.v_proj.weight", {kNumKVHeads * kHeadDim, kHiddenSize}, linear_dtype);
        add(p + "self_attn.o_proj.weight", {kHiddenSize, kNumAttentionHeads * kHeadDim}, linear_dtype);
        add(p + "self_attn.q_norm.weight", {kHeadDim}, DType::FP16);
        add(p + "self_attn.k_norm.weight", {kHeadDim}, DType::FP16);

        add(p + "mlp_conv.base_kernel", {2, kConvKernelSize, kHiddenSize}, DType::FP16);
        add(p + "mlp_conv.kernel_projection.weight", {kConvProjOut, kHiddenSize}, linear_dtype);

        add(p + "mlp.gate_proj.weight", {kIntermediateSize, kHiddenSize}, linear_dtype);
        add(p + "mlp.up_proj.weight", {kIntermediateSize, kHiddenSize}, linear_dtype);
        add(p + "mlp.down_proj.weight", {kHiddenSize, kIntermediateSize}, linear_dtype);
    }

    // CPU-only candidate selector codebooks (2 tensors, placed at the VERY END of the file!)
    add("candidate_selector.predecessor_codebook", {kVocabSize, kSelectorRank}, DType::FP16, true);
    add("candidate_selector.successor_codebook", {kVocabSize, kSelectorRank}, DType::FP16, true);

    // Reject any unexpected extra tensors so nothing in model.safetensors is silently skipped.
    std::set<std::string_view> expected;
    for (const auto& j : jobs) expected.insert(j.name);
    for (const auto& [key, _] : catalog) {
        if (!expected.contains(key)) fail("unexpected extra tensor in DFlash2 safetensors: " + key);
    }
    return jobs;
}

struct Manifest {
    Q4M5Header header{};
    std::vector<TensorDirectoryEntry> entries;
    U64 gpu_prefix_bytes = 0;
    U64 cpu_codebook_bytes = 0;
};

Manifest build_manifest(std::vector<DFlash2Job>& jobs) {
    auto align_16k = [](U64 n) { return (n + kVmAlignment - 1) & ~(kVmAlignment - 1); };
    const auto count = static_cast<std::uint32_t>(jobs.size());

    const U64 dir_offset = sizeof(Q4M5Header);
    const U64 data_offset = align_16k(dir_offset + U64{count} * sizeof(TensorDirectoryEntry));

    Manifest m{};
    m.header = Q4M5Header{
        q4m5_magic,
        q4m5_version,
        sizeof(Q4M5Header),
        count,
        sizeof(TensorDirectoryEntry),
        dir_offset,
        data_offset,
        0,
        0u, // Standard Q4M5 flags = 0 (strictly within q4m5_valid_flags_mask).
        {},
    };

    // Place ALL GPU tensors FIRST (sorted deterministically), then CPU-only codebooks AT THE VERY END.
    std::sort(jobs.begin(), jobs.end(), [](const DFlash2Job& a, const DFlash2Job& b) {
        return std::tuple(a.cpu_only, std::string_view(a.name)) < std::tuple(b.cpu_only, std::string_view(b.name));
    });

    m.entries.reserve(count);
    U64 offset = data_offset;
    bool seen_cpu_only = false;
    for (auto& job : jobs) {
        auto& e = m.entries.emplace_back();
        if (job.name.size() >= e.name.size() || job.shape.size() > e.shape.size())
            fail("tensor directory name or rank too large: " + job.name);
        std::copy(job.name.begin(), job.name.end(), e.name.begin());
        std::copy(job.shape.begin(), job.shape.end(), e.shape.begin());
        e.rank = static_cast<std::uint32_t>(job.shape.size());
        e.dtype = job.dtype;
        e.offset = job.offset = align_16k(offset);
        e.byte_size = job.bytes();
        if (job.cpu_only && !seen_cpu_only) {
            m.gpu_prefix_bytes = e.offset;
            seen_cpu_only = true;
        }
        if (job.cpu_only) m.cpu_codebook_bytes += e.byte_size;
        offset = e.offset + e.byte_size;
    }
    if (!seen_cpu_only) m.gpu_prefix_bytes = offset;
    m.header.file_bytes = offset;
    return m;
}

Half to_finite_half(float x, const char* context) {
    if (!std::isfinite(x)) fail(std::string("nonfinite ") + context);
    const float clamped = std::clamp(x, -kFp16Max, kFp16Max);
    const Half h = static_cast<Half>(clamped);
    if (!std::isfinite(static_cast<float>(h))) fail(std::string("nonfinite FP16 ") + context);
    return h;
}

// Exact Split-SoA Q4_G64 affine quantizer matching shaders/common.metal & pack_mtp_qwen4.cpp:
//   - Row layout (K % 64 == 0, G = K / 64):
//       bytes [0 .. K/2):          unsigned nibbles q in 0..15 (low nibble = even, high nibble = odd)
//       bytes [K/2 .. K/2 + 4*G):  G little-endian FP16 {scale, bias} pairs (half2)
//   - Decode: w = float(q) * float(scale) + float(bias)
//   - FP16-first quantization: round {scale, bias} to IEEE FP16 first, then quantize against exact stored params.
void quantize_bf16_row_q4_g64(const char* src_row, U64 k, char* dst_row, const std::string& name) {
    constexpr std::size_t GroupSize = q4_g64_elements;
    const U64 groups = k / GroupSize;
    const U64 packed_bytes = k / 2;
    const uint16x8_t exp_mask = vdupq_n_u16(0x7F80u);
    const uint32x4_t v15 = vdupq_n_u32(15u);

    for (U64 g = 0; g < groups; ++g) {
        const char* g_src = src_row + g * GroupSize * 2;
        float vals[GroupSize];
        float32x4_t vmin = vdupq_n_f32(std::numeric_limits<float>::infinity());
        float32x4_t vmax = vdupq_n_f32(-std::numeric_limits<float>::infinity());
        uint16x8_t nonfinite = vdupq_n_u16(0);

        for (std::size_t i = 0; i < GroupSize; i += 8) {
            std::uint16_t tmp[8];
            std::memcpy(tmp, g_src + 2 * i, sizeof(tmp));
            const uint16x8_t u = vld1q_u16(tmp);
            nonfinite = vorrq_u16(nonfinite, vceqq_u16(vandq_u16(u, exp_mask), exp_mask));
            const float32x4_t f0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u), 16));
            const float32x4_t f1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(u), 16));
            vst1q_f32(vals + i, f0);
            vst1q_f32(vals + i + 4, f1);
            vmin = vminq_f32(vmin, vminq_f32(f0, f1));
            vmax = vmaxq_f32(vmax, vmaxq_f32(f0, f1));
        }
        if (vmaxvq_u16(nonfinite) != 0) fail("nonfinite BF16 weight in " + name);

        const float w_min = vminvq_f32(vmin);
        const float w_max = vmaxvq_f32(vmax);
        const float raw_scale = (w_max - w_min) / 15.0f;
        if (!std::isfinite(w_min) || !std::isfinite(w_max) || !std::isfinite(raw_scale))
            fail("nonfinite affine group range in " + name);

        const Half scale_h = to_finite_half(raw_scale, "Q4 affine scale");
        const Half bias_h = to_finite_half(w_min, "Q4 affine bias");
        const float scale_f = static_cast<float>(scale_h);
        const float bias_f = static_cast<float>(bias_h);

        auto* q_dst = reinterpret_cast<std::uint8_t*>(dst_row + g * (GroupSize / 2));
        if (scale_f == 0.0f) {
            std::memset(q_dst, 0, GroupSize / 2);
        } else {
            const float32x4_t vbias = vdupq_n_f32(bias_f);
            const float32x4_t vscale = vdupq_n_f32(scale_f);
            auto q4_chunk4 = [&](const float* p) -> uint16x4_t {
#pragma clang fp contract(off)
                const float32x4_t x = vld1q_f32(p);
                const float32x4_t norm = vdivq_f32(vsubq_f32(x, vbias), vscale);
                return vmovn_u32(vminq_u32(vcvtaq_u32_f32(norm), v15));
            };
            auto q4_chunk16 = [&](const float* p) -> uint8x16_t {
                const uint16x8_t lo = vcombine_u16(q4_chunk4(p), q4_chunk4(p + 4));
                const uint16x8_t hi = vcombine_u16(q4_chunk4(p + 8), q4_chunk4(p + 12));
                return vcombine_u8(vmovn_u16(lo), vmovn_u16(hi));
            };
            for (std::size_t i = 0; i < GroupSize; i += 32) {
                const uint8x16_t a = q4_chunk16(vals + i);
                const uint8x16_t b = q4_chunk16(vals + i + 16);
                const uint8x16_t evens = vuzp1q_u8(a, b);
                const uint8x16_t odds = vuzp2q_u8(a, b);
                vst1q_u8(q_dst + i / 2, vorrq_u8(evens, vshlq_n_u8(odds, 4)));
            }
        }

        const Half pair[2] = {scale_h, bias_h};
        std::memcpy(dst_row + packed_bytes + g * 4, pair, sizeof(pair));
    }
}

void pack_fp16_job(const char* src, const DFlash2Job& job, const AtomicOutputFile& out, unsigned max_threads) {
    // Standard Qwen3 weights & norms stored verbatim (NO 1+w adjustment!).
    const U64 values = product(job.shape);
    const U64 threads = values >= 131072 ? std::min<U64>(values / 65536, max_threads) : 1;
    std::vector<std::exception_ptr> errors(static_cast<std::size_t>(threads));
    {
        std::vector<std::jthread> workers;
        workers.reserve(static_cast<std::size_t>(threads));
        for (U64 t = 0; t < threads; ++t) {
            workers.emplace_back([&, t] {
                try {
                    const U64 begin = (values * t / threads) & ~7ull;
                    const U64 end = (t + 1 == threads) ? values : ((values * (t + 1) / threads) & ~7ull);
                    const U64 count = end - begin;
                    if (!count) return;
                    std::vector<Half> buf(static_cast<std::size_t>(count));
                    const uint16x8_t exp_mask = vdupq_n_u16(0x7F80u);
                    const float32x4_t vmin_clamp = vdupq_n_f32(-kFp16Max);
                    const float32x4_t vmax_clamp = vdupq_n_f32(kFp16Max);
                    U64 i = 0;
                    for (; i + 8 <= count; i += 8) {
                        std::uint16_t raw[8];
                        std::memcpy(raw, src + 2 * (begin + i), sizeof(raw));
                        const uint16x8_t u = vld1q_u16(raw);
                        if (vmaxvq_u16(vceqq_u16(vandq_u16(u, exp_mask), exp_mask)) != 0)
                            fail("nonfinite BF16 weight in " + job.name);
                        const float32x4_t f0 = vminq_f32(vmaxq_f32(
                            vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u), 16)), vmin_clamp), vmax_clamp);
                        const float32x4_t f1 = vminq_f32(vmaxq_f32(
                            vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(u), 16)), vmin_clamp), vmax_clamp);
                        const float16x8_t h = vcombine_f16(vcvt_f16_f32(f0), vcvt_f16_f32(f1));
                        vst1q_f16(reinterpret_cast<__fp16*>(buf.data() + i), h);
                    }
                    for (; i < count; ++i) {
                        const float x = std::bit_cast<float>(
                            std::uint32_t(load_unaligned<std::uint16_t>(src + 2 * (begin + i))) << 16);
                        buf[static_cast<std::size_t>(i)] = to_finite_half(x, "BF16->FP16 weight");
                    }
                    out.write(job.offset + begin * sizeof(Half), buf.data(), buf.size() * sizeof(Half));
                } catch (...) {
                    errors[static_cast<std::size_t>(t)] = std::current_exception();
                }
            });
        }
    }
    for (const auto& err : errors)
        if (err) std::rethrow_exception(err);
}

void pack_q4_g64_job(const char* src, const DFlash2Job& job, const AtomicOutputFile& out, unsigned max_threads) {
    const U64 values = product(job.shape);
    const U64 k = job.shape.back();
    const U64 rows = values / k;
    const U64 src_row_bytes = k * 2;
    const U64 dst_stride = q4_g64_row_bytes(k);

    const U64 threads = rows >= 256 ? std::min<U64>(rows / 64, max_threads) : 1;
    std::vector<std::exception_ptr> errors(static_cast<std::size_t>(threads));
    {
        std::vector<std::jthread> workers;
        workers.reserve(static_cast<std::size_t>(threads));
        for (U64 t = 0; t < threads; ++t) {
            workers.emplace_back([&, t] {
                try {
                    const U64 r_begin = rows * t / threads;
                    const U64 r_end = rows * (t + 1) / threads;
                    const U64 count = r_end - r_begin;
                    if (!count) return;
                    std::vector<char> buf(static_cast<std::size_t>(count * dst_stride));
                    for (U64 i = 0; i < count; ++i) {
                        quantize_bf16_row_q4_g64(
                            src + (r_begin + i) * src_row_bytes, k, buf.data() + i * dst_stride, job.name);
                    }
                    out.write(job.offset + r_begin * dst_stride, buf.data(), buf.size());
                } catch (...) {
                    errors[static_cast<std::size_t>(t)] = std::current_exception();
                }
            });
        }
    }
    for (const auto& err : errors)
        if (err) std::rethrow_exception(err);
}

void convert(const fs::path& in_safetensors, const fs::path& out_q4m5, PackMode mode) {
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();

    const InputFile input(in_safetensors);
    const packer::Destination destination(input.fd, out_q4m5);
    const auto catalog = read_safetensors_catalog(input);
    auto jobs = build_dflash2_jobs(catalog, mode);
    const auto manifest = build_manifest(jobs);

    const Mapping full_map(input, 0, input.size);
    AtomicOutputFile out(destination);
    out.write(0, &manifest.header, sizeof(manifest.header));
    out.write(manifest.header.directory_offset, manifest.entries.data(),
              manifest.entries.size() * sizeof(TensorDirectoryEntry));

    const unsigned max_threads = std::clamp(std::thread::hardware_concurrency(), 1u, 12u);
    U64 fp16_gpu_bytes = 0, q4_g64_bytes = 0, fp16_cpu_bytes = 0;
    for (const auto& job : jobs) {
        const char* src = full_map.at(job.src->begin);
        switch (job.dtype) {
        case DType::FP16:
            pack_fp16_job(src, job, out, max_threads);
            if (job.cpu_only) fp16_cpu_bytes += job.bytes();
            else fp16_gpu_bytes += job.bytes();
            break;
        case DType::Q4_G64:
            pack_q4_g64_job(src, job, out, max_threads);
            q4_g64_bytes += job.bytes();
            break;
        default: fail("unsupported job dtype: " + job.name);
        }
    }

    out.commit(manifest.header.file_bytes);
    const double secs = std::chrono::duration<double>(Clock::now() - t0).count();
    std::cerr << "Packed " << manifest.entries.size() << " DFlash2 tensors (mode="
              << (mode == PackMode::Q4 ? "q4" : "f16") << ") in " << secs << " s\n"
              << "  total_file_bytes  = " << manifest.header.file_bytes << " ("
              << (static_cast<double>(manifest.header.file_bytes) / 1e6) << " MB)\n"
              << "  gpu_prefix_bytes  = " << manifest.gpu_prefix_bytes << " ("
              << (static_cast<double>(manifest.gpu_prefix_bytes) / 1e6)
              << " MB; Q4_G64=" << (static_cast<double>(q4_g64_bytes) / 1e6)
              << " MB, FP16_GPU=" << (static_cast<double>(fp16_gpu_bytes) / 1e6) << " MB)\n"
              << "  cpu_codebooks     = " << fp16_cpu_bytes << " ("
              << (static_cast<double>(fp16_cpu_bytes) / 1e6) << " MB at offset "
              << manifest.gpu_prefix_bytes << ")\n"
              << "  output            = " << out_q4m5 << '\n';
}

void print_usage() {
    std::cerr << "Usage: pack_dflash2_qwen4 [--mode q4|f16] <in_dflash2_bf16.safetensors> <out_dflash2.q4m5>\n";
}

} // namespace

int main(int argc, char** argv) {
    PackMode mode = PackMode::Q4;
    std::vector<const char*> positional;
    bool end_of_options = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (!end_of_options && arg == "--") {
            end_of_options = true;
            continue;
        }
        if (!end_of_options && arg == "--mode") {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for --mode\n";
                print_usage();
                return 2;
            }
            const std::string_view val(argv[++i]);
            if (val == "q4") mode = PackMode::Q4;
            else if (val == "f16") mode = PackMode::F16;
            else {
                std::cerr << "Invalid --mode value: " << val << " (expected q4 or f16)\n";
                print_usage();
                return 2;
            }
            continue;
        }
        if (!end_of_options && arg.starts_with("--mode=")) {
            const std::string_view val = arg.substr(7);
            if (val == "q4") mode = PackMode::Q4;
            else if (val == "f16") mode = PackMode::F16;
            else {
                std::cerr << "Invalid --mode value: " << val << " (expected q4 or f16)\n";
                print_usage();
                return 2;
            }
            continue;
        }
        if (!end_of_options && arg.starts_with('-')) {
            std::cerr << "Unknown option: " << arg << '\n';
            print_usage();
            return 2;
        }
        positional.push_back(argv[i]);
    }
    if (positional.size() != 2) {
        print_usage();
        return 2;
    }
    try {
        convert(positional[0], positional[1], mode);
    } catch (const std::exception& e) {
        std::cerr << "pack_dflash2_qwen4: " << e.what() << '\n';
        return 1;
    }
    return 0;
}

#include "qwen4/config.hpp"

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
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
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
using namespace config;
using namespace format;
using namespace std::string_view_literals;
using U64 = std::uint64_t;
using Shape = std::vector<U64>;
using Half = _Float16;
static_assert(std::endian::native == std::endian::little && sizeof(Half) == 2 && sizeof(off_t) == 8);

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
    explicit AtomicOutputFile(const fs::path& final_path)
        : final_path_(final_path),
          tmp_path_(final_path.string() + ".tmp." + std::to_string(getpid())) {
        if (final_path_.has_parent_path()) fs::create_directories(final_path_.parent_path());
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
        if (rename(tmp_path_.c_str(), final_path_.c_str()) < 0) io_error("rename", final_path_);
        committed_ = true;
    }

private:
    fs::path final_path_;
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

struct MtpJob {
    std::string name;
    Shape shape;
    DType dtype;
    bool is_gate_up_expert = false;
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
        case DType::Q4_G128:
            if (k % q4_g128_elements) fail("Q4_G128 last dimension not multiple of 128: " + name);
            return (values / k) * q4_g128_row_bytes(k);
        case DType::Q2_G64:
            if (k % q2_g64_elements) fail("Q2_G64 last dimension not multiple of 64: " + name);
            return (values / k) * q2_g64_row_bytes(k);
        default: fail("unsupported output dtype for " + name);
        }
    }
};

std::vector<MtpJob> build_mtp_jobs(const std::map<std::string, SourceTensor, std::less<>>& catalog, bool q2_experts) {
    constexpr auto H = hidden_size;
    constexpr auto SH = hc_hidden_size;
    constexpr auto R = hc_lowrank;
    constexpr auto S = hc_count;
    constexpr auto E = num_experts;
    constexpr auto I = moe_intermediate_size;
    constexpr auto SI = shared_expert_intermediate_size;
    constexpr auto Q = qsa_query_dim;
    constexpr auto KV = qsa_kv_dim;
    constexpr auto IQK = indexer_qk_dim;
    constexpr auto IHD = indexer_head_dim;
    constexpr auto HD = head_dim;

    std::vector<MtpJob> jobs;
    jobs.reserve(31);
    auto add = [&](std::string name, Shape shape, DType dtype, bool gate_up = false) {
        const auto it = catalog.find(name);
        if (it == catalog.end()) fail("missing expected MTP tensor: " + name);
        const auto& t = it->second;
        if (t.dtype != "BF16") fail("expected BF16 tensor for " + name + ", got " + t.dtype);
        if (t.shape != shape) fail("unexpected shape for " + name);
        const auto expected_bytes = product(shape) * 2;
        if (t.end - t.begin != expected_bytes) fail("unexpected byte length for " + name);
        jobs.push_back({std::move(name), std::move(shape), dtype, gate_up, &t, 0});
    };

    // MTP pre-FC norms & projections (4 tensors)
    add("mtp.pre_fc_norm_embedding.weight", {H}, DType::FP16);
    add("mtp.pre_fc_norm_hidden.weight", {SH}, DType::FP16);
    add("mtp.fc_embedding.weight", {H, H}, DType::Q4_G64);
    add("mtp.fc_hidden.weight", {H, H}, DType::Q4_G64);

    // MTP final hyper-connection mixer (3 tensors)
    add("mtp.hyper_connection_mixer.hc_norm.weight", {SH}, DType::FP16);
    add("mtp.hyper_connection_mixer.input_mix_weight_down.weight", {R, SH}, DType::Q4_G64);
    add("mtp.hyper_connection_mixer.input_mix_weight_up.weight", {SH, R}, DType::Q4_G64);

    // MTP layer 0 attn_hyper_connection (4 tensors)
    const std::string l0 = std::string(hf_keys::mtp_layer_prefix) + "0.";
    add(l0 + "attn_hyper_connection.hc_norm.weight", {SH}, DType::FP16);
    add(l0 + "attn_hyper_connection.input_mix_weight_down.weight", {R, SH}, DType::Q4_G64);
    add(l0 + "attn_hyper_connection.input_mix_weight_up.weight", {SH, R}, DType::Q4_G64);
    add(l0 + "attn_hyper_connection.block_inject_weight.weight", {S, SH}, DType::Q4_G64);

    // MTP layer 0 mlp_hyper_connection (4 tensors)
    add(l0 + "mlp_hyper_connection.hc_norm.weight", {SH}, DType::FP16);
    add(l0 + "mlp_hyper_connection.input_mix_weight_down.weight", {R, SH}, DType::Q4_G64);
    add(l0 + "mlp_hyper_connection.input_mix_weight_up.weight", {SH, R}, DType::Q4_G64);
    add(l0 + "mlp_hyper_connection.block_inject_weight.weight", {S, SH}, DType::Q4_G64);

    // MTP layer 0 full-attention QSA + indexer (9 tensors)
    add(l0 + "self_attn.q_proj.weight", {2 * Q, H}, DType::Q4_G64);
    add(l0 + "self_attn.k_proj.weight", {KV, H}, DType::Q4_G64);
    add(l0 + "self_attn.v_proj.weight", {KV, H}, DType::Q4_G64);
    add(l0 + "self_attn.o_proj.weight", {H, Q}, DType::Q4_G64);
    add(l0 + "self_attn.q_norm.weight", {HD}, DType::FP16);
    add(l0 + "self_attn.k_norm.weight", {HD}, DType::FP16);
    add(l0 + "self_attn.indexer.index_qk_proj.weight", {IQK, H}, DType::Q4_G64);
    add(l0 + "self_attn.indexer.q_layernorm.weight", {IHD}, DType::FP16);
    add(l0 + "self_attn.indexer.k_layernorm.weight", {IHD}, DType::FP16);

    // MTP layer 0 MoE + shared expert (7 tensors)
    const DType expert_dtype = q2_experts ? DType::Q2_G64 : DType::Q4_G128;
    add(l0 + "mlp.gate.weight", {E, H}, DType::FP16);
    add(l0 + "mlp.experts.gate_up_proj", {E, 2 * I, H}, expert_dtype, true);
    add(l0 + "mlp.experts.down_proj", {E, H, I}, expert_dtype, false);
    add(l0 + "mlp.shared_expert.gate_proj.weight", {SI, H}, DType::Q4_G64);
    add(l0 + "mlp.shared_expert.up_proj.weight", {SI, H}, DType::Q4_G64);
    add(l0 + "mlp.shared_expert.down_proj.weight", {H, SI}, DType::Q4_G64);
    add(l0 + "mlp.shared_expert_gate.weight", {1, H}, DType::Q4_G64);

    // Reject any unexpected mtp.* tensors so no MTP weight is ever silently skipped.
    std::set<std::string_view> expected_names;
    for (const auto& j : jobs) expected_names.insert(j.name);
    for (const auto& [key, _] : catalog) {
        if (key.starts_with("mtp.") && !expected_names.contains(key))
            fail("unexpected extra MTP tensor in input: " + key);
    }
    return jobs;
}

struct Manifest {
    Q4M5Header header{};
    std::vector<TensorDirectoryEntry> entries;
};

Manifest build_manifest(std::vector<MtpJob>& jobs, bool norm_topk_prob, bool interleave_gate_up) {
    auto align_16k = [](U64 n) { return (n + kVmAlignment - 1) & ~(kVmAlignment - 1); };
    const auto count = static_cast<std::uint32_t>(jobs.size());
    std::uint32_t flags = 0;
    if (norm_topk_prob) flags |= q4m5_flag_norm_topk_prob;
    if (interleave_gate_up) flags |= q4m5_flag_interleaved_gate_up;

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
        flags,
        {},
    };

    // Sort jobs deterministically by HF key name for reproducible binaries.
    std::sort(jobs.begin(), jobs.end(), [](const MtpJob& a, const MtpJob& b) { return a.name < b.name; });

    m.entries.reserve(count);
    U64 offset = data_offset;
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
        offset = e.offset + e.byte_size;
    }
    m.header.file_bytes = offset;
    return m;
}

float bf16_to_float(const char* p) {
    return std::bit_cast<float>(std::uint32_t(load_unaligned<std::uint16_t>(p)) << 16);
}

Half to_finite_half(float x, const char* context) {
    if (!std::isfinite(x)) fail(std::string("nonfinite ") + context);
    const float clamped = std::clamp(x, -kFp16Max, kFp16Max);
    const Half h = static_cast<Half>(clamped);
    if (!std::isfinite(static_cast<float>(h))) fail(std::string("nonfinite FP16 ") + context);
    return h;
}

template <std::size_t GroupSize>
void quantize_bf16_row(const char* src_row, U64 k, char* dst_row, const std::string& name) {
    static_assert(GroupSize == 64 || GroupSize == 128);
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

        // FP16-first affine quantization: round {scale, bias} to IEEE FP16 first,
        // then quantize all group elements against the exact stored FP16 parameters.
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
                // FCVTAU rounds ties away from zero and saturates negative values to 0.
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

void quantize_bf16_row_q2_g64(const char* src_row, U64 k, char* dst_row, const std::string& name) {
    constexpr std::size_t G = q2_g64_elements;
    const U64 groups = k / G;
    const U64 packed_bytes = k / 4;
    const uint16x8_t exp_mask = vdupq_n_u16(0x7F80u);

    for (U64 g = 0; g < groups; ++g) {
        const char* g_src = src_row + g * G * 2;
        float vals[G];
        float32x4_t vmin = vdupq_n_f32(std::numeric_limits<float>::infinity());
        float32x4_t vmax = vdupq_n_f32(-std::numeric_limits<float>::infinity());
        uint16x8_t nonfinite = vdupq_n_u16(0);

        for (std::size_t i = 0; i < G; i += 8) {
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
        if (!std::isfinite(w_min) || !std::isfinite(w_max))
            fail("nonfinite affine group range in " + name);

        double sw = 0.0, sw2 = 0.0;
        for (std::size_t i = 0; i < G; ++i) {
            const double v = vals[i];
            sw += v;
            sw2 += v * v;
        }
        const double mean = sw / static_cast<double>(G);
        const double var = std::max(0.0, sw2 / static_cast<double>(G) - mean * mean);
        const double std_dev = std::sqrt(var);

        Half best_scale_h = static_cast<Half>(0.0f);
        Half best_bias_h = to_finite_half(static_cast<float>(mean), "Q2 affine bias");
        std::uint8_t best_q[G]{};

        if (w_max > w_min) {
            double best_mse = std::numeric_limits<double>::infinity();
            const std::array<std::pair<double, double>, 2> inits = {{
                {(static_cast<double>(w_max) - static_cast<double>(w_min)) / 3.0, static_cast<double>(w_min)},
                {std_dev > 0.0 ? 0.9957 * std_dev : (static_cast<double>(w_max) - static_cast<double>(w_min)) / 3.0,
                 mean - 1.5 * (std_dev > 0.0 ? 0.9957 * std_dev : (static_cast<double>(w_max) - static_cast<double>(w_min)) / 3.0)},
            }};

            for (const auto [s0, b0] : inits) {
                double s = s0, b = b0;
                std::uint8_t q[G]{};
                // Alternating Lloyd-Max / OLS refinement on q in {0, 1, 2, 3}.
                for (int iter = 0; iter < 4; ++iter) {
                    if (s <= 0.0 || !std::isfinite(s) || !std::isfinite(b)) break;
                    const double inv_s = 1.0 / s;
                    double sq = 0.0, sq2 = 0.0, sqw = 0.0;
                    for (std::size_t i = 0; i < G; ++i) {
                        const double w = vals[i];
                        const int qi = std::clamp(static_cast<int>(std::llround((w - b) * inv_s)), 0, 3);
                        q[i] = static_cast<std::uint8_t>(qi);
                        const double qd = static_cast<double>(qi);
                        sq += qd;
                        sq2 += qd * qd;
                        sqw += qd * w;
                    }
                    const double denom = static_cast<double>(G) * sq2 - sq * sq;
                    if (denom <= 1e-12) break;
                    const double s_new = (static_cast<double>(G) * sqw - sq * sw) / denom;
                    const double b_new = (sw - s_new * sq) / static_cast<double>(G);
                    if (s_new <= 0.0 || !std::isfinite(s_new) || !std::isfinite(b_new)) break;
                    s = s_new;
                    b = b_new;
                }

                // FP16-first quantization: round (scale, bias) to IEEE FP16 first, then quantize
                // all 64 weights against the exact stored FP16 parameters and measure exact MSE.
                Half sh = to_finite_half(static_cast<float>(std::max(0.0, s)), "Q2 affine scale");
                Half bh = to_finite_half(static_cast<float>(b), "Q2 affine bias");
                float sf = static_cast<float>(sh);
                float bf = static_cast<float>(bh);
                if (sf <= 0.0f) {
                    sh = static_cast<Half>(0.0f);
                    bh = to_finite_half(static_cast<float>(mean), "Q2 affine bias");
                    sf = 0.0f;
                    bf = static_cast<float>(bh);
                }
                double mse = 0.0;
                for (std::size_t i = 0; i < G; ++i) {
                    int qi = 0;
                    if (sf > 0.0f) {
#pragma clang fp contract(off)
                        const float norm = (vals[i] - bf) / sf;
                        qi = std::clamp(static_cast<int>(std::lround(norm)), 0, 3);
                    }
                    q[i] = static_cast<std::uint8_t>(qi);
                    const double recon = static_cast<double>(qi) * static_cast<double>(sf) + static_cast<double>(bf);
                    const double diff = recon - static_cast<double>(vals[i]);
                    mse += diff * diff;
                }
                if (mse < best_mse) {
                    best_mse = mse;
                    best_scale_h = sh;
                    best_bias_h = bh;
                    std::memcpy(best_q, q, G);
                }
            }
        }

        // Pack 64 2-bit codes into 4 little-endian uint32_t words (16 bytes), LSB-first.
        std::uint32_t words[4];
        for (int w = 0; w < 4; ++w) {
            std::uint32_t word = 0;
            for (int lane = 0; lane < 16; ++lane) {
                word |= static_cast<std::uint32_t>(best_q[w * 16 + lane] & 3u) << (2 * lane);
            }
            words[w] = word;
        }
        std::memcpy(dst_row + g * 16, words, sizeof(words));

        const Half pair[2] = {best_scale_h, best_bias_h};
        std::memcpy(dst_row + packed_bytes + g * 4, pair, sizeof(pair));
    }
}

void pack_fp16_job(const char* src, const MtpJob& job, const AtomicOutputFile& out) {
    // Official HF BF16 norm weights already use the (1 + w) convention: NEVER subtract 1.0!
    const U64 values = product(job.shape);
    std::vector<Half> buf(static_cast<std::size_t>(values));
    for (U64 i = 0; i < values; ++i) {
        const float x = bf16_to_float(src + 2 * i);
        if (!std::isfinite(x)) fail("nonfinite BF16 weight in " + job.name);
        buf[static_cast<std::size_t>(i)] = to_finite_half(x, "BF16->FP16 weight");
    }
    out.write(job.offset, buf.data(), buf.size() * sizeof(Half));
}

void pack_q4_g64_job(const char* src, const MtpJob& job, const AtomicOutputFile& out, unsigned max_threads) {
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
                        quantize_bf16_row<q4_g64_elements>(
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

void pack_q4_g128_expert_job(const char* src, const MtpJob& job, const AtomicOutputFile& out,
                             bool interleave_gate_up, unsigned max_threads) {
    if (job.shape.size() != 3) fail("expected 3D expert tensor: " + job.name);
    const U64 experts = job.shape[0];
    const U64 rows = job.shape[1];
    const U64 k = job.shape[2];
    const U64 src_row_bytes = k * 2;
    const U64 dst_stride = q4_g128_row_bytes(k);
    const U64 expert_bytes = rows * dst_stride;
    const bool interleave = job.is_gate_up_expert && interleave_gate_up;
    if (interleave && (rows % 2 != 0)) fail("odd gate_up row count: " + job.name);
    const U64 half_rows = rows / 2;

    constexpr U64 batch = 4;
    const U64 threads = std::min<U64>(experts, max_threads);
    std::vector<std::exception_ptr> errors(static_cast<std::size_t>(threads));
    {
        std::vector<std::jthread> workers;
        workers.reserve(static_cast<std::size_t>(threads));
        for (U64 t = 0; t < threads; ++t) {
            workers.emplace_back([&, t] {
                try {
                    const U64 e_begin = experts * t / threads;
                    const U64 e_end = experts * (t + 1) / threads;
                    if (e_begin >= e_end) return;
                    std::vector<char> buf(static_cast<std::size_t>(std::min(batch, e_end - e_begin) * expert_bytes));
                    for (U64 e = e_begin; e < e_end;) {
                        const U64 n = std::min(batch, e_end - e);
                        for (U64 i = 0; i < n; ++i) {
                            const char* src_e = src + (e + i) * rows * src_row_bytes;
                            char* dst_e = buf.data() + i * expert_bytes;
                            if (interleave) {
                                // Pack [E, I, 2, H]: interleaved (gate[j], up[j]) row pairs per expert.
                                for (U64 j = 0; j < half_rows; ++j) {
                                    quantize_bf16_row<q4_g128_elements>(
                                        src_e + j * src_row_bytes, k, dst_e + (2 * j) * dst_stride, job.name);
                                    quantize_bf16_row<q4_g128_elements>(
                                        src_e + (half_rows + j) * src_row_bytes, k,
                                        dst_e + (2 * j + 1) * dst_stride, job.name);
                                }
                            } else {
                                for (U64 r = 0; r < rows; ++r) {
                                    quantize_bf16_row<q4_g128_elements>(
                                        src_e + r * src_row_bytes, k, dst_e + r * dst_stride, job.name);
                                }
                            }
                        }
                        out.write(job.offset + e * expert_bytes, buf.data(), static_cast<std::size_t>(n * expert_bytes));
                        e += n;
                    }
                } catch (...) {
                    errors[static_cast<std::size_t>(t)] = std::current_exception();
                }
            });
        }
    }
    for (const auto& err : errors)
        if (err) std::rethrow_exception(err);
}

void pack_q2_g64_expert_job(const char* src, const MtpJob& job, const AtomicOutputFile& out,
                            bool interleave_gate_up, unsigned max_threads) {
    if (job.shape.size() != 3) fail("expected 3D expert tensor: " + job.name);
    const U64 experts = job.shape[0];
    const U64 rows = job.shape[1];
    const U64 k = job.shape[2];
    const U64 src_row_bytes = k * 2;
    const U64 dst_stride = q2_g64_row_bytes(k);
    const U64 expert_bytes = rows * dst_stride;
    const bool interleave = job.is_gate_up_expert && interleave_gate_up;
    if (interleave && (rows % 2 != 0)) fail("odd gate_up row count: " + job.name);
    const U64 half_rows = rows / 2;

    constexpr U64 batch = 4;
    const U64 threads = std::min<U64>(experts, max_threads);
    std::vector<std::exception_ptr> errors(static_cast<std::size_t>(threads));
    {
        std::vector<std::jthread> workers;
        workers.reserve(static_cast<std::size_t>(threads));
        for (U64 t = 0; t < threads; ++t) {
            workers.emplace_back([&, t] {
                try {
                    const U64 e_begin = experts * t / threads;
                    const U64 e_end = experts * (t + 1) / threads;
                    if (e_begin >= e_end) return;
                    std::vector<char> buf(static_cast<std::size_t>(std::min(batch, e_end - e_begin) * expert_bytes));
                    for (U64 e = e_begin; e < e_end;) {
                        const U64 n = std::min(batch, e_end - e);
                        for (U64 i = 0; i < n; ++i) {
                            const char* src_e = src + (e + i) * rows * src_row_bytes;
                            char* dst_e = buf.data() + i * expert_bytes;
                            if (interleave) {
                                // Pack [E, I, 2, H]: interleaved (gate[j], up[j]) row pairs per expert.
                                for (U64 j = 0; j < half_rows; ++j) {
                                    quantize_bf16_row_q2_g64(
                                        src_e + j * src_row_bytes, k, dst_e + (2 * j) * dst_stride, job.name);
                                    quantize_bf16_row_q2_g64(
                                        src_e + (half_rows + j) * src_row_bytes, k,
                                        dst_e + (2 * j + 1) * dst_stride, job.name);
                                }
                            } else {
                                for (U64 r = 0; r < rows; ++r) {
                                    quantize_bf16_row_q2_g64(
                                        src_e + r * src_row_bytes, k, dst_e + r * dst_stride, job.name);
                                }
                            }
                        }
                        out.write(job.offset + e * expert_bytes, buf.data(), static_cast<std::size_t>(n * expert_bytes));
                        e += n;
                    }
                } catch (...) {
                    errors[static_cast<std::size_t>(t)] = std::current_exception();
                }
            });
        }
    }
    for (const auto& err : errors)
        if (err) std::rethrow_exception(err);
}

void convert(const fs::path& in_safetensors, const fs::path& out_q4m5, bool norm_topk_prob,
             bool interleave_gate_up, bool q2_experts) {
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();

    const InputFile input(in_safetensors);
    const auto catalog = read_safetensors_catalog(input);
    auto jobs = build_mtp_jobs(catalog, q2_experts);
    const auto manifest = build_manifest(jobs, norm_topk_prob, interleave_gate_up);

    const Mapping full_map(input, 0, input.size);
    AtomicOutputFile out(out_q4m5);
    out.write(0, &manifest.header, sizeof(manifest.header));
    out.write(manifest.header.directory_offset, manifest.entries.data(),
              manifest.entries.size() * sizeof(TensorDirectoryEntry));

    const unsigned max_threads = std::clamp(std::thread::hardware_concurrency(), 1u, 12u);
    U64 fp16_bytes = 0, q4_g64_bytes = 0, q4_g128_bytes = 0, q2_g64_bytes = 0;
    for (const auto& job : jobs) {
        const char* src = full_map.at(job.src->begin);
        switch (job.dtype) {
        case DType::FP16:
            pack_fp16_job(src, job, out);
            fp16_bytes += job.bytes();
            break;
        case DType::Q4_G64:
            pack_q4_g64_job(src, job, out, max_threads);
            q4_g64_bytes += job.bytes();
            break;
        case DType::Q4_G128:
            pack_q4_g128_expert_job(src, job, out, interleave_gate_up, max_threads);
            q4_g128_bytes += job.bytes();
            break;
        case DType::Q2_G64:
            pack_q2_g64_expert_job(src, job, out, interleave_gate_up, max_threads);
            q2_g64_bytes += job.bytes();
            break;
        default: fail("unsupported job dtype: " + job.name);
        }
    }

    out.commit(manifest.header.file_bytes);
    const double secs = std::chrono::duration<double>(Clock::now() - t0).count();
    std::cerr << "Packed " << manifest.entries.size() << " MTP tensors in " << secs << " s ("
              << manifest.header.file_bytes << " bytes = " << (static_cast<double>(manifest.header.file_bytes) / 1e6)
              << " MB; Q2_G64=" << (static_cast<double>(q2_g64_bytes) / 1e6)
              << " MB, Q4_G128=" << (static_cast<double>(q4_g128_bytes) / 1e6)
              << " MB, Q4_G64=" << (static_cast<double>(q4_g64_bytes) / 1e6)
              << " MB, FP16=" << (static_cast<double>(fp16_bytes) / 1e6)
              << " MB, norm_topk_prob=" << (norm_topk_prob ? "true" : "false")
              << ", interleave_gate_up=" << (interleave_gate_up ? "true" : "false")
              << ", q2_experts=" << (q2_experts ? "true" : "false") << ") -> " << out_q4m5 << '\n';
}

} // namespace

int main(int argc, char** argv) {
    bool interleave_gate_up = true;
    bool norm_topk_prob = true;
    bool q2_experts = false;
    std::vector<const char*> positional;
    bool end_of_options = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (!end_of_options && arg == "--") {
            end_of_options = true;
            continue;
        }
        if (!end_of_options && arg == "--interleave-gate-up") {
            interleave_gate_up = true;
            continue;
        }
        if (!end_of_options && arg == "--no-interleave-gate-up") {
            interleave_gate_up = false;
            continue;
        }
        if (!end_of_options && arg == "--norm-topk-prob") {
            norm_topk_prob = true;
            continue;
        }
        if (!end_of_options && arg == "--no-norm-topk-prob") {
            norm_topk_prob = false;
            continue;
        }
        if (!end_of_options && arg == "--q2-experts") {
            q2_experts = true;
            continue;
        }
        if (!end_of_options && arg == "--no-q2-experts") {
            q2_experts = false;
            continue;
        }
        if (!end_of_options && arg.starts_with('-')) {
            std::cerr << "Unknown option: " << arg << '\n'
                      << "Usage: pack_mtp_qwen4 [--q2-experts | --no-q2-experts] "
                         "[--interleave-gate-up | --no-interleave-gate-up] "
                         "[--norm-topk-prob | --no-norm-topk-prob] <in_mtp_bf16.safetensors> <out_mtp.q4m5>\n";
            return 2;
        }
        positional.push_back(argv[i]);
    }
    if (positional.size() != 2) {
        std::cerr << "Usage: pack_mtp_qwen4 [--q2-experts | --no-q2-experts] "
                     "[--interleave-gate-up | --no-interleave-gate-up] "
                     "[--norm-topk-prob | --no-norm-topk-prob] <in_mtp_bf16.safetensors> <out_mtp.q4m5>\n";
        return 2;
    }
    try {
        convert(positional[0], positional[1], norm_topk_prob, interleave_gate_up, q2_experts);
    } catch (const std::exception& e) {
        std::cerr << "pack_mtp_qwen4: " << e.what() << '\n';
        return 1;
    }
    return 0;
}

#include "q3_clipping.hpp"
#include "qwen4/config.hpp"
#include "qwen4/engram_streamer.hpp"

#include <algorithm>
#include <bit>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <filesystem>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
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
using namespace config;
using namespace format;
using namespace std::string_view_literals;
using U64 = std::uint64_t;
using Shape = std::vector<U64>;
using Half = _Float16;
static_assert(std::endian::native == std::endian::little && sizeof(Half) == 2 && sizeof(off_t) == 8);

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

template<class T> T load(const char* p) {
    T value;
    std::memcpy(&value, p, sizeof(T));
    return value;
}

struct Json {
    struct Number { std::string_view text; };
    using Object = std::map<std::string, Json, std::less<>>;
    using Array = std::vector<Json>;
    std::variant<std::nullptr_t, bool, Number, std::string, Array, Object> value;

    const Json& at(std::string_view key) const {
        const auto& obj = std::get<Object>(value);
        const auto it = obj.find(key);
        if (it == obj.end()) fail("missing JSON key: " + std::string(key));
        return it->second;
    }
    const Json* find(std::string_view key) const {
        const auto& obj = std::get<Object>(value);
        const auto it = obj.find(key);
        return it == obj.end() ? nullptr : &it->second;
    }
    U64 uint() const {
        const auto text = std::get<Number>(value).text;
        U64 result;
        const auto [end, err] = std::from_chars(text.data(), text.data() + text.size(), result);
        if (err != std::errc{} || end != text.data() + text.size()) fail("expected unsigned JSON integer");
        return result;
    }
    bool boolean() const {
        if (!std::holds_alternative<bool>(value)) fail("expected JSON boolean");
        return std::get<bool>(value);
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
    void space() { while (peek() && " \t\r\n"sv.find(peek()) != text_.npos) ++pos_; }
    bool take(char c) {
        if (peek() != c) return false;
        ++pos_;
        return true;
    }
    void require(char c) { if (!take(c)) error(); }
    void literal(std::string_view word) {
        if (!text_.substr(pos_).starts_with(word)) error();
        pos_ += word.size();
    }
    unsigned hex4() {
        unsigned n = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = peek();
            if (c >= '0' && c <= '9') n = 16 * n + c - '0';
            else if (c >= 'a' && c <= 'f') n = 16 * n + 10 + c - 'a';
            else if (c >= 'A' && c <= 'F') n = 16 * n + 10 + c - 'A';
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
            if (c != '\\') { s.push_back(static_cast<char>(c)); continue; }
            const auto escaped = peek();
            if (!escaped) error();
            ++pos_;
            switch (escaped) {
            case '"': case '\\': case '/': s.push_back(escaped); break;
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
                } else if (cp >= 0xDC00 && cp <= 0xDFFF) error();
                if (cp < 0x80) s.push_back(static_cast<char>(cp));
                else {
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
        do { ++pos_; } while (digit(peek()));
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
                do { arr.push_back(parse_value(depth + 1)); space(); } while (take(','));
                require(']');
            }
            return {std::move(arr)};
        }
        if (peek() == '"') return {string()};
        if (peek() == 't') { literal("true"); return {true}; }
        if (peek() == 'f') { literal("false"); return {false}; }
        if (peek() == 'n') { literal("null"); return {nullptr}; }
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
        size = st.st_size;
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
        bytes_ = length + delta;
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

class OutputFile {
public:
    explicit OutputFile(const fs::path& path) : path_(path) {
        if ((fd_ = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0666)) < 0)
            io_error("create", path);
#ifdef F_NOCACHE
        // Output is written once and not reused; avoid competing with the mapped input for cache.
        (void)fcntl(fd_, F_NOCACHE, 1);
#endif
    }
    ~OutputFile() {
        if (fd_ >= 0) close(fd_);
        if (!keep_) unlink(path_.c_str());
    }
    OutputFile(const OutputFile&) = delete;
    OutputFile& operator=(const OutputFile&) = delete;
    void write(U64 offset, const void* data, std::size_t bytes) const {
        auto* p = static_cast<const char*>(data);
        while (bytes) {
            const auto n = pwrite(fd_, p, bytes, static_cast<off_t>(offset));
            if (n < 0 && errno == EINTR) continue;
            if (n < 0) io_error("write", path_);
            if (n == 0) fail("short write: " + path_.string());
            bytes -= n;
            offset += n;
            p += n;
        }
    }
    void finish(U64 bytes) {
        if (fsync(fd_) < 0) io_error("fsync", path_);
        struct stat st{};
        if (fstat(fd_, &st) < 0) io_error("fstat", path_);
        if (static_cast<U64>(st.st_size) != bytes) fail("unexpected output size: " + path_.string());
        const auto fd = fd_;
        fd_ = -1;
        if (close(fd) < 0) io_error("close", path_);
    }
    void keep() { keep_ = true; }

private:
    fs::path path_;
    int fd_;
    bool keep_ = false;
};

constexpr float kFp16Max = 65504.0f;
using LayerPrecisions = std::array<DType, num_hidden_layers>;

LayerPrecisions read_layer_precisions(const fs::path& path) {
    const InputFile file(path);
    const Mapping map(file, 0, file.size);
    const auto root = JsonParser({map.at(0), file.size}, path).parse();
    if (!std::holds_alternative<Json::Object>(root.value)) fail("--layer-precision-map: expected a JSON object");
    if (root.find("dpa"))
        fail("per-expert DPA precision maps are not supported by Q4M5; generate a --mode per-layer map");
    const auto* layers = root.find("layers");
    if (!layers) layers = &root;
    const auto* obj = std::get_if<Json::Object>(&layers->value);
    if (!obj) fail("--layer-precision-map: expected 'layers' to be an object");
    LayerPrecisions result{};
    for (std::size_t i = 0; i < result.size(); ++i) {
        const auto key = std::to_string(i);
        const auto* entry = layers->find(key);
        if (!entry) fail("--layer-precision-map: missing layer " + key);
        const auto* precision = std::get_if<std::string>(&entry->value);
        if (precision && *precision == "q2") result[i] = DType::Q2_G64;
        else if (precision && *precision == "q3") result[i] = DType::Q3_G64;
        else if (precision && *precision == "q4") result[i] = DType::Q4_G128;
        else fail("--layer-precision-map: invalid precision for layer " + key + " (expected q2, q3 or q4)");
    }
    if (obj->size() != result.size()) fail("--layer-precision-map: expected only layer keys 0..39");
    return result;
}

struct ModelConfig {
    unsigned bits = 4;
    U64 seed = 1234;
    bool norm_topk_prob = true;
};

ModelConfig read_config(const fs::path& path) {
    const InputFile file(path);
    const Mapping map(file, 0, file.size);
    const auto root = JsonParser({map.at(0), file.size}, path).parse();
    const auto& q = root.at("quantization");
    const auto bits = q.at("bits").uint();
    if ((bits != 3 && bits != 4) || q.at("group_size").uint() != q4_g64_elements || q.at("mode").str() != "affine")
        fail("expected MLX 3- or 4-bit affine quantization with group_size=64");
    const auto& cfg = root.at("text_config");
    const std::pair<std::string_view, U64> fields[] = {
        {"num_hidden_layers", num_hidden_layers}, {"hidden_size", hidden_size}, {"vocab_size", vocab_size},
        {"eos_token_id", eos_token_id}, {"num_experts", num_experts}, {"num_experts_per_tok", num_experts_per_tok},
        {"moe_intermediate_size", moe_intermediate_size}, {"shared_expert_intermediate_size", shared_expert_intermediate_size},
        {"hc_count", hc_count}, {"hc_lowrank", hc_lowrank}, {"ngram_vocab_size_base", ngram_vocab_size_base},
        {"ngram_size", ngram_size}, {"heads_per_ngram", heads_per_ngram}, {"ple_embed_dim", ple_embed_dim},
        {"ple_conv_kernel_size", ple_conv_kernel_size}, {"linear_conv_kernel_dim", linear_conv_kernel_dim},
        {"linear_num_key_heads", linear_num_key_heads}, {"linear_num_value_heads", linear_num_value_heads},
        {"linear_key_head_dim", linear_key_head_dim}, {"linear_value_head_dim", linear_value_head_dim},
        {"num_attention_heads", num_attention_heads}, {"num_key_value_heads", num_key_value_heads}, {"head_dim", head_dim},
        {"indexer_head_dim", indexer_head_dim}, {"indexer_n_heads", indexer_n_heads}, {"indexer_kv_heads", indexer_kv_heads},
    };
    if (root.at("model_type").str() != model_type || cfg.at("model_type").str() != text_model_type)
        fail("expected the Qwen4 MoE text checkpoint");
    for (const auto& [key, expected] : fields)
        if (cfg.at(key).uint() != expected) fail("unexpected text_config field: " + std::string(key));
    const auto& layers = std::get<Json::Array>(cfg.at("layer_types").value);
    const auto& ple = std::get<Json::Array>(cfg.at("ple_layer_ids").value);
    if (layers.size() != layer_types.size() || ple.size() != 1 || ple[0].uint() != ple_layer_ids[0])
        fail("unexpected layer layout");
    for (std::size_t i = 0; i < layers.size(); ++i) {
        const auto& kind = layers[i].str();
        const bool ok = layer_types[i] == LayerType::linear_attention
            ? (kind == "linear_attention")
            : (kind == "full_attention" || kind == "indexed_attention");
        if (!ok) fail("unexpected attention kind at layer " + std::to_string(i));
    }

    ModelConfig out{};
    out.bits = static_cast<unsigned>(bits);
    auto find_opt = [&](std::string_view key) -> const Json* {
        if (const auto* v = cfg.find(key); v && !std::holds_alternative<std::nullptr_t>(v->value)) return v;
        if (const auto* v = root.find(key); v && !std::holds_alternative<std::nullptr_t>(v->value)) return v;
        return nullptr;
    };
    if (const auto* seed = find_opt("seed")) out.seed = seed->uint();
    if (const auto* norm_topk = find_opt("norm_topk_prob")) out.norm_topk_prob = norm_topk->boolean();
    return out;
}

struct Tensor {
    std::size_t shard;
    Shape shape;
    std::string dtype;
    U64 begin, end;
};

class Catalog {
public:
    explicit Catalog(const fs::path& dir) {
        const InputFile file(dir / "model.safetensors.index.json");
        const Mapping map(file, 0, file.size);
        const auto index = JsonParser({map.at(0), file.size}, file.path).parse();
        std::map<std::string, std::vector<std::string>> keys_by_shard;
        for (const auto& [key, filename] : std::get<Json::Object>(index.at("weight_map").value)) {
            const fs::path name = filename.str();
            if (name != name.filename() || name.extension() != ".safetensors" || filename.str().find('\0') != std::string::npos)
                fail("invalid shard filename in index");
            keys_by_shard[filename.str()].push_back(key);
        }
        for (const auto& [name, keys] : keys_by_shard) {
            const auto shard = paths.size();
            const auto& path = paths.emplace_back(dir / name);
            read_shard(path, shard, keys);
        }
    }
    const Tensor& get(const std::string& key) const {
        const auto it = tensors_.find(key);
        if (it == tensors_.end()) fail("missing MLX tensor: " + key);
        return it->second;
    }
    const Tensor* find(const std::string& key) const {
        const auto it = tensors_.find(key);
        return it == tensors_.end() ? nullptr : &it->second;
    }
    std::vector<fs::path> paths;

private:
    std::map<std::string, Tensor, std::less<>> tensors_;

    void read_shard(const fs::path& path, std::size_t shard, const std::vector<std::string>& keys) {
        const InputFile file(path);
        const Mapping prefix(file, 0, sizeof(U64));
        const auto bytes = load<U64>(prefix.at(0));
        if (!bytes || bytes > 100'000'000 || bytes > file.size - sizeof(U64))
            fail("invalid safetensors header length: " + path.string());
        const auto data_start = sizeof(U64) + bytes;
        const Mapping map(file, sizeof(U64), bytes);
        const auto root = JsonParser({map.at(sizeof(U64)), bytes}, path).parse();
        std::vector<std::pair<U64, U64>> extents;
        for (const auto& key : keys) {
            const auto& entry = root.at(key);
            const auto& offsets = std::get<Json::Array>(entry.at("data_offsets").value);
            Shape shape;
            for (const auto& dim : std::get<Json::Array>(entry.at("shape").value)) shape.push_back(dim.uint());
            if (offsets.size() != 2) fail("invalid safetensors offsets: " + key);
            const auto start = offsets[0].uint(), end = offsets[1].uint();
            if (start >= end || end > file.size - data_start) fail("safetensors range outside shard: " + key);
            extents.emplace_back(start, end);
            tensors_.emplace(key, Tensor{shard, std::move(shape), entry.at("dtype").str(), data_start + start, data_start + end});
        }
        std::sort(extents.begin(), extents.end());
        for (std::size_t i = 1; i < extents.size(); ++i)
            if (extents[i].first < extents[i - 1].second) fail("overlapping tensors: " + path.string());
    }
};

struct Source {
    const Tensor* weight = nullptr;
    const Tensor* scale = nullptr;
    const Tensor* bias = nullptr;
};

void check_tensor(const Tensor& tensor, const Shape& dims, std::string_view dtype, U64 item_bytes,
                  const std::string& key) {
    if (tensor.shape != dims || tensor.dtype != dtype || tensor.end - tensor.begin != product(dims) * item_bytes)
        fail("wrong MLX shape, dtype or byte count: " + key);
}
Source affine(const Catalog& catalog, const std::string& key, Shape dims, unsigned bits) {
    if (dims.back() % q4_g64_elements) fail("MLX last dimension is not group-aligned: " + key);
    dims.back() /= q4_g64_elements;
    const auto& scale = catalog.get(key + ".scales");
    const auto& bias = catalog.get(key + ".biases");
    check_tensor(scale, dims, "BF16", 2, key + ".scales");
    check_tensor(bias, dims, "BF16", 2, key + ".biases");
    dims.back() *= q4_g64_elements * bits / 32; // MLX uint32 words per affine group.
    const auto& weight = catalog.get(key + ".weight");
    check_tensor(weight, dims, "U32", 4, key + ".weight");
    return {&weight, &scale, &bias};
}

bool fold_one(std::string_view name) {
    constexpr auto suffixes = std::array{"q_layernorm.weight"sv, "k_layernorm.weight"sv, "q_norm.weight"sv,
        "k_norm.weight"sv, "hc_norm.weight"sv, "norm_key.weight"sv, "norm_query.weight"sv, "norm_conv.weight"sv};
    return std::any_of(suffixes.begin(), suffixes.end(), [&](auto suffix) { return name.ends_with(suffix); });
}

struct Job {
    std::string name;
    Shape shape;
    DType dtype;
    Source first, second{};  // Two sources mean per-expert gate/up concatenation.
    U64 first_row = 0;       // Select rows from a fused HC down projection.
    bool engram = false;
    U64 offset = 0;
    bool from_expert_catalog = false;

    U64 bytes() const {
        const auto values = product(shape), k = shape.back();
        switch (dtype) {
        case DType::FP16: return values * sizeof(Half);
        case DType::Q2_G64:
            if (k % q2_g64_elements) fail("Q2_G64 last dimension is not group-aligned: " + name);
            return values / k * q2_g64_row_bytes(k);
        case DType::Q3_G64:
            if (k % q3_block_elements) fail("Q3_G64 last dimension is not group-aligned: " + name);
            return values / q3_block_elements * sizeof(Q3Block64);
        case DType::Q4_G64: return values / k * q4_g64_row_bytes(k);
        case DType::Q4_G128:
            if (k % q4_g128_elements) fail("Q4_G128 last dimension is not group-aligned: " + name);
            return values / k * q4_g128_row_bytes(k);
        default: fail("unsupported output dtype for " + name);
        }
    }
};

struct SourceView {
    const char* weight = nullptr;
    const char* scale = nullptr;
    const char* bias = nullptr;
};

class MappedSource {
public:
    MappedSource(const Source& src, const Catalog& catalog, std::size_t primary_shard, const InputFile& primary) {
        const std::array tensors{src.weight, src.scale, src.bias};
        const std::array dest{&view.weight, &view.scale, &view.bias};
        for (std::size_t i = 0; i < tensors.size(); ++i) {
            if (!tensors[i] || *dest[i]) continue;
            const auto shard = tensors[i]->shard;
            U64 begin = tensors[i]->begin, end = tensors[i]->end;
            for (std::size_t j = i + 1; j < tensors.size(); ++j) {
                if (!tensors[j] || tensors[j]->shard != shard) continue;
                begin = std::min(begin, tensors[j]->begin);
                end = std::max(end, tensors[j]->end);
            }
            // Most planes share a shard, but the checkpoint can split them at a shard boundary.
            if (shard == primary_shard) maps_[i].emplace(primary, begin, end - begin);
            else maps_[i].emplace(InputFile(catalog.paths[shard]), begin, end - begin);
            for (std::size_t j = i; j < tensors.size(); ++j)
                if (tensors[j] && tensors[j]->shard == shard) *dest[j] = maps_[i]->at(tensors[j]->begin);
        }
    }
    SourceView view;

private:
    std::array<std::optional<Mapping>, 3> maps_;
};

// Keep this inventory in lockstep with src/engine.mm weight_specs(). Source names
// and layout are MLX, but every directory key and logical shape is HF.
std::vector<Job> weight_jobs(const Catalog& catalog, unsigned bits,
                             const Catalog* hybrid_q3_catalog = nullptr,
                             bool requant_q3_experts = false,
                             const std::optional<LayerPrecisions>& precisions = std::nullopt) {
    std::vector<Job> jobs;
    const auto dense = bits == 4 ? DType::Q4_G64 : DType::FP16;
    const auto default_expert = (hybrid_q3_catalog || requant_q3_experts || bits == 3u)
        ? DType::Q3_G64 : DType::Q4_G128;
    auto quant = [&](std::string name, const std::string& key, Shape dims, DType dtype3 = DType::FP16) {
        const auto src = affine(catalog, key, dims, bits);
        jobs.push_back({std::move(name), std::move(dims), bits == 4 ? DType::Q4_G64 : dtype3, src});
    };
    auto raw = [&](std::string name, const std::string& key, Shape dims) {
        const auto& src = catalog.get(key);
        auto input_dims = dims;
        if (key.ends_with(".conv1d.weight") && src.shape == Shape{dims[0], dims[2], 1}) {
            // (C,K,1) -> (C,1,K) only moves a singleton axis. The bytes are already in order.
            std::swap(input_dims[1], input_dims[2]);
        }
        check_tensor(src, input_dims, "BF16", 2, key);
        jobs.push_back({std::move(name), std::move(dims), DType::FP16, {&src}});
    };
    auto hc = [&](const std::string& out, const std::string& in, bool inject) {
        raw(out + "hc_norm.weight", in + "hc_norm.weight", {hc_hidden_size});
        const auto src = affine(catalog, in + "input_mix_weight_down", {hc_lowrank + (inject ? hc_count : 0), hc_hidden_size}, bits);
        jobs.push_back({out + "input_mix_weight_down.weight", {hc_lowrank, hc_hidden_size}, dense, src});
        if (inject)
            jobs.push_back({out + "block_inject_weight.weight", {hc_count, hc_hidden_size}, dense, src, {}, hc_lowrank});
        quant(out + "input_mix_weight_up.weight", in + "input_mix_weight_up", {hc_hidden_size, hc_lowrank});
    };

    constexpr auto H = hidden_size, SH = hc_hidden_size, E = num_experts, I = moe_intermediate_size;
    constexpr auto SI = shared_expert_intermediate_size, DH = linear_num_value_heads, DV = linear_value_dim;
    constexpr auto Q = qsa_query_dim, KV = qsa_kv_dim;
    quant(std::string(hf_keys::embed_tokens), "model.embed_tokens", {vocab_size, H}, DType::Q3_G64);
    quant(std::string(hf_keys::lm_head), "lm_head", {vocab_size, H}, DType::Q3_G64);
    hc(std::string(hf_keys::mixer_prefix), "model.hyper_connection_mixer.", false);
    for (std::size_t l = 0; l < layer_types.size(); ++l) {
        const auto suffix = std::to_string(l) + '.';
        const auto out = std::string(hf_keys::layer_prefix) + suffix;
        const auto in = "model.layers." + suffix;
        auto r = [&](const char* key, Shape dims) { raw(out + key, in + key, std::move(dims)); };
        auto q = [&](const char* key, Shape dims, DType dtype = DType::FP16) {
            quant(out + key + ".weight", in + key, std::move(dims), dtype);
        };
        hc(out + "attn_hyper_connection.", in + "attn_hyper_connection.", true);
        hc(out + "mlp_hyper_connection.", in + "mlp_hyper_connection.", true);
        if (layer_types[l] == LayerType::linear_attention) {
            r("linear_attn.A_log", {DH});
            r("linear_attn.conv1d.weight", {linear_qkv_dim, 1, linear_conv_kernel_dim});
            r("linear_attn.dt_bias", {DH});
            q("linear_attn.in_proj_a", {DH, H});
            q("linear_attn.in_proj_b", {DH, H});
            q("linear_attn.in_proj_qkv", {linear_qkv_dim, H}, DType::Q3_G64);
            q("linear_attn.in_proj_z", {DV, H}, DType::Q3_G64);
            r("linear_attn.norm.weight", {linear_value_head_dim});
            q("linear_attn.out_proj", {H, DV}, DType::Q3_G64);
        } else {
            q("self_attn.indexer.index_qk_proj", {indexer_qk_dim, H});
            r("self_attn.indexer.k_layernorm.weight", {indexer_head_dim});
            r("self_attn.indexer.q_layernorm.weight", {indexer_head_dim});
            r("self_attn.k_norm.weight", {head_dim});
            q("self_attn.k_proj", {KV, H});
            q("self_attn.o_proj", {H, Q});
            r("self_attn.q_norm.weight", {head_dim});
            q("self_attn.q_proj", {2 * Q, H});
            q("self_attn.v_proj", {KV, H});
        }
        const auto expert = precisions ? (*precisions)[l] : default_expert;
        // Preserve native MLX3 codes on Q3 layers. Both Q2 and Q4 must
        // come from the primary MLX4 catalog, including the down rotation.
        const bool from_expert_cat = hybrid_q3_catalog && expert == DType::Q3_G64;
        const auto& expert_cat = from_expert_cat ? *hybrid_q3_catalog : catalog;
        const unsigned expert_bits = from_expert_cat ? 3u : bits;
        jobs.push_back({out + "mlp.experts.down_proj", {E, H, I}, expert,
                        affine(expert_cat, in + "mlp.switch_mlp.down_proj", {E, H, I}, expert_bits),
                        {}, 0, false, 0, from_expert_cat});
        jobs.push_back({out + "mlp.experts.gate_up_proj", {E, 2 * I, H}, expert,
                        affine(expert_cat, in + "mlp.switch_mlp.gate_proj", {E, I, H}, expert_bits),
                        affine(expert_cat, in + "mlp.switch_mlp.up_proj", {E, I, H}, expert_bits),
                        0, false, 0, from_expert_cat});
        r("mlp.gate.weight", {E, H});
        q("mlp.shared_expert.down_proj", {H, SI});
        q("mlp.shared_expert.gate_proj", {SI, H});
        q("mlp.shared_expert.up_proj", {SI, H});
        q("mlp.shared_expert_gate", {1, H});
        if (l + 1 == ple_layer_ids[0]) {
            r("ple.conv1d.weight", {SH, 1, ple_conv_kernel_size});
            q("ple.key_proj", {SH, ple_embed_dim});
            r("ple.norm_conv.weight", {SH});
            r("ple.norm_key.weight", {SH});
            r("ple.norm_query.weight", {SH});
            q("ple.value_proj", {H, ple_embed_dim});
        }
    }
    return jobs;
}

engram::Multipliers load_layer_multipliers(const Catalog& catalog, U64 seed) {
    constexpr auto layer = ple_layer_ids[0];
    const auto layer_idx = std::to_string(layer - 1);
    const std::array<std::string, 2> candidates = {
        "model.layers." + layer_idx + ".ple.ple_embedding.layer_multipliers",
        "model.language_model.layers." + layer_idx + ".ple.ple_embedding.layer_multipliers",
    };
    const Tensor* found = nullptr;
    std::string found_key;
    for (const auto& key : candidates) {
        if (const auto* t = catalog.find(key)) {
            found = t;
            found_key = key;
            break;
        }
    }
    if (!found) return engram::build_layer_multipliers(seed, 0);

    if (found->shape != Shape{ngram_size} || (found->dtype != "I64" && found->dtype != "U64") ||
        found->end - found->begin != ngram_size * sizeof(U64))
        fail("invalid checkpoint layer_multipliers tensor: " + found_key);

    const InputFile file(catalog.paths[found->shard]);
    const Mapping map(file, found->begin, found->end - found->begin);
    constexpr auto max_multiplier =
        static_cast<U64>(std::numeric_limits<std::int64_t>::max()) / vocab_size;
    engram::Multipliers multipliers{};
    for (std::size_t i = 0; i < ngram_size; ++i) {
        U64 m = 0;
        if (found->dtype == "I64") {
            const auto signed_val = load<std::int64_t>(map.at(found->begin + i * sizeof(std::int64_t)));
            if (signed_val <= 0) fail("nonpositive checkpoint layer_multiplier in " + found_key);
            m = static_cast<U64>(signed_val);
        } else {
            m = load<U64>(map.at(found->begin + i * sizeof(U64)));
        }
        if (m == 0 || m % 2 == 0 || m > max_multiplier)
            fail("invalid checkpoint layer_multiplier value in " + found_key);
        multipliers[i] = m;
    }
    return multipliers;
}

EngramHeader add_engram_jobs(const Catalog& catalog, std::vector<Job>& jobs, const ModelConfig& cfg) {
    const auto row_bytes = cfg.bits == 4 ? engram_row_q4_g64_bytes : engram_row_q3_bytes;
    const auto row_format = cfg.bits == 4 ? DType::Q4_G64 : DType::Q3_G64;
    const auto table = engram::build_compact_vocab_table(row_bytes, 0);
    constexpr auto layer = ple_layer_ids[0];
    const auto prefix = "model.layers." + std::to_string(layer - 1) + ".ple.ple_embedding.ngram_embedding.";
    for (std::size_t h = 0; h < ngram_heads; ++h) {
        auto key = prefix + std::to_string(h);
        Shape shape{table.prime_sizes[h], ngram_head_dim};
        const auto src = affine(catalog, key, shape, cfg.bits);
        jobs.push_back({std::move(key), std::move(shape), row_format, src, {}, 0, true, table.file_offsets[h]});
    }
    const auto multipliers = load_layer_multipliers(catalog, cfg.seed);
    return {engram_magic, engram_version, sizeof(EngramHeader), row_bytes, row_format,
            layer, vocab_size, eos_token_id, ngram_heads, ngram_head_dim, ngram_size, heads_per_ngram,
            engram_flag_compact_rows, table.file_bytes, table.prime_sizes, table.file_offsets,
            multipliers, {}};
}

struct Manifest {
    Q4M5Header header;
    std::vector<TensorDirectoryEntry> entries;
};

Manifest layout(std::vector<Job>& jobs, const ModelConfig& cfg, bool interleave_gate_up, bool fwht_moe_down) {
    constexpr U64 vm_alignment = 16 * 1024;
    static_assert(vm_alignment % q4m5_tensor_alignment == 0);
    const auto bits = cfg.bits;
    const U64 alignment = bits == 4 ? vm_alignment : q4m5_tensor_alignment;
    const auto align_tensor = [alignment](U64 n) { return (n + alignment - 1) & ~(alignment - 1); };
    const auto count = std::count_if(jobs.begin(), jobs.end(), [](const Job& job) { return !job.engram; });
    std::uint32_t flags = 0;
    if (cfg.norm_topk_prob) flags |= q4m5_flag_norm_topk_prob;
    if (interleave_gate_up) flags |= q4m5_flag_interleaved_gate_up;
    if (fwht_moe_down) flags |= q4m5_flag_fwht_moe_down;
    Manifest out{{q4m5_magic, q4m5_version, sizeof(Q4M5Header), static_cast<std::uint32_t>(count),
        sizeof(TensorDirectoryEntry), sizeof(Q4M5Header), align_tensor(sizeof(Q4M5Header) + count * sizeof(TensorDirectoryEntry)),
        0, flags, {}}, {}};
    auto offset = out.header.data_offset;
    const auto order = [bits](const Job& job) {
        // In Q4 mode Metal can stop mapping at the start of the CPU-only embedding.
        return std::tuple(bits == 4 && job.name == hf_keys::embed_tokens,
                          job.from_expert_catalog,
                          job.first.weight->shard, job.first.weight->begin, std::string_view(job.name));
    };
    std::sort(jobs.begin(), jobs.end(), [&](const Job& a, const Job& b) { return order(a) < order(b); });
    out.entries.reserve(count);
    for (auto& job : jobs) {
        if (job.engram) continue;
        auto& entry = out.entries.emplace_back();
        if (job.name.size() >= entry.name.size() || job.shape.size() > entry.shape.size()) fail("tensor directory field too long");
        std::copy(job.name.begin(), job.name.end(), entry.name.begin());
        std::copy(job.shape.begin(), job.shape.end(), entry.shape.begin());
        entry.rank = static_cast<std::uint32_t>(job.shape.size());
        entry.dtype = job.dtype;
        entry.offset = job.offset = align_tensor(offset);
        entry.byte_size = job.bytes();
        offset = entry.offset + entry.byte_size;
    }
    out.header.file_bytes = offset;
    return out;
}

float bf16(const char* p) { return std::bit_cast<float>(std::uint32_t(load<std::uint16_t>(p)) << 16); }

Half to_finite_half(float x, const char* context) {
    if (!std::isfinite(x)) fail(std::string("nonfinite ") + context);
    const float clamped = std::clamp(x, -kFp16Max, kFp16Max);
    const Half h = static_cast<Half>(clamped);
    if (!std::isfinite(static_cast<float>(h))) fail(std::string("nonfinite FP16 ") + context);
    return h;
}

void store_pair(char* dst, float scale, float bias) {
    const Half pair[] = {to_finite_half(scale, "affine scale"), to_finite_half(bias, "affine bias")};
    std::memcpy(dst, pair, sizeof(pair));
}

struct PackedGroup4 {
    uint8x16_t lo0, hi0, lo1, hi1;
    float scale, bias;

    PackedGroup4(const char* packed, const char* s, const char* b) : scale(bf16(s)), bias(bf16(b)) {
        const auto* p = reinterpret_cast<const std::uint8_t*>(packed);
        const auto a = vld1q_u8(p), c = vld1q_u8(p + 16), mask = vdupq_n_u8(15);
        lo0 = vandq_u8(a, mask);
        hi0 = vshrq_n_u8(a, 4);
        lo1 = vandq_u8(c, mask);
        hi1 = vshrq_n_u8(c, 4);
    }

    std::pair<float, float> range() const {
#pragma clang fp contract(off)
        // The affine map is monotone, so only the smallest/largest used nibble can be an extremum.
        const auto min_q = vminvq_u8(vminq_u8(vminq_u8(lo0, hi0), vminq_u8(lo1, hi1)));
        const auto max_q = vmaxvq_u8(vmaxq_u8(vmaxq_u8(lo0, hi0), vmaxq_u8(lo1, hi1)));
        const float a = min_q * scale + bias, b = max_q * scale + bias;
        return scale < 0 ? std::pair{b, a} : std::pair{a, b};
    }

    uint8x16_t code_table(float out_scale, float out_bias, unsigned max_code) const {
        // Dequantize and round each of the 16 possible values once, then apply the table to all 64.
        const auto quant = [&](float32x4_t q) {
#pragma clang fp contract(off)
            const auto w = vaddq_f32(vmulq_n_f32(q, scale), vdupq_n_f32(bias));
            const auto normalized = vdivq_f32(vsubq_f32(w, vdupq_n_f32(out_bias)), vdupq_n_f32(out_scale));
            // FCVTAU rounds ties away from zero and saturates negative results to zero.
            return vmovn_u32(vminq_u32(vcvtaq_u32_f32(normalized), vdupq_n_u32(max_code)));
        };
        const auto lo = vcombine_u16(quant(float32x4_t{0, 1, 2, 3}), quant(float32x4_t{4, 5, 6, 7}));
        const auto hi = vcombine_u16(quant(float32x4_t{8, 9, 10, 11}), quant(float32x4_t{12, 13, 14, 15}));
        return vcombine_u8(vmovn_u16(lo), vmovn_u16(hi));
    }

    void requantize(char* dst, float out_scale, float out_bias) const {
        const auto table = code_table(out_scale, out_bias, 15);
        auto* p = reinterpret_cast<std::uint8_t*>(dst);
        vst1q_u8(p, vorrq_u8(vqtbl1q_u8(table, lo0), vshlq_n_u8(vqtbl1q_u8(table, hi0), 4)));
        vst1q_u8(p + 16, vorrq_u8(vqtbl1q_u8(table, lo1), vshlq_n_u8(vqtbl1q_u8(table, hi1), 4)));
    }
};

void pack_q4_g128_rows(SourceView src, U64 first_row, U64 count, U64 k, char* dst, U64 dst_stride = 0) {
    const auto packed_bytes = k / 2, param_bytes = k / q4_g64_elements * 2;
    constexpr auto pair_bytes = q4_g128_elements / 2;
    const auto stride = dst_stride ? dst_stride : q4_g128_row_bytes(k);
    const auto* packed = src.weight + first_row * packed_bytes;
    const auto* s = src.scale + first_row * param_bytes;
    const auto* b = src.bias + first_row * param_bytes;
    for (U64 r = 0; r < count; ++r, dst += stride) {
        for (U64 g = 0; g < k / q4_g128_elements; ++g, packed += pair_bytes, s += 4, b += 4) {
            const PackedGroup4 a(packed, s, b), c(packed + pair_bytes / 2, s + 2, b + 2);
            if (!std::isfinite(a.scale) || !std::isfinite(a.bias) ||
                !std::isfinite(c.scale) || !std::isfinite(c.bias))
                fail("nonfinite MLX expert affine group");
            const auto [a_min, a_max] = a.range();
            const auto [c_min, c_max] = c.range();
            const auto min = std::min(a_min, c_min), max = std::max(a_max, c_max);
            const auto raw_scale = (max - min) / 15.0f;
            if (!std::isfinite(a_min) || !std::isfinite(a_max) || !std::isfinite(c_min) ||
                !std::isfinite(c_max) || !std::isfinite(raw_scale))
                fail("nonfinite MLX expert affine group");
            // Convert {scale, min} to IEEE FP16 first, then quantize all 128 elements
            // against those exact stored FP16 affine parameters (avoids double-rounding
            // and handles subnormal scale underflow to 0.0 safely).
            const Half scale_h = to_finite_half(raw_scale, "Q4_G128 scale");
            const Half bias_h = to_finite_half(min, "Q4_G128 bias");
            const float scale_f = static_cast<float>(scale_h);
            const float bias_f = static_cast<float>(bias_h);
            auto* q = dst + g * pair_bytes;
            if (scale_f == 0.0f) std::memset(q, 0, pair_bytes);
            else {
                a.requantize(q, scale_f, bias_f);
                c.requantize(q + pair_bytes / 2, scale_f, bias_f);
            }
            const Half pair[] = {scale_h, bias_h};
            std::memcpy(dst + packed_bytes + g * 4, pair, sizeof(pair));
        }
    }
}

template<class PackRows>
void pack_experts(SourceView src, SourceView other, const Job& job, const OutputFile& out,
                  bool interleave_gate_up, PackRows pack_rows) {
    const auto experts = job.shape[0], rows = job.shape[1], k = job.shape[2];
    const auto rows_per_source = other.weight ? rows / 2 : rows;
    const auto expert_bytes = job.bytes() / experts, stride = expert_bytes / rows;
    // Use contiguous ranges and bounded scratch buffers. Every worker writes disjoint offsets.
    const U64 batch = job.dtype == DType::Q4_G128 ? 4 : 8;
    const auto threads = std::min<U64>(experts, std::clamp(std::thread::hardware_concurrency(), 1u, 12u));
    std::vector<std::exception_ptr> errors(threads);
    {
        std::vector<std::jthread> workers;
        workers.reserve(threads);
        for (U64 t = 0; t < threads; ++t) {
            workers.emplace_back([&, t] {
                try {
                    const auto begin = experts * t / threads, end = experts * (t + 1) / threads;
                    std::vector<char> buffer(std::min(batch, end - begin) * expert_bytes);
                    for (auto e = begin; e < end;) {
                        const auto n = std::min(batch, end - e);
                        if (!other.weight) {
                            pack_rows(src, e * rows, n * rows, k, buffer.data(), stride);
                        } else {
                            // [E, I, 2, H] row pairs or [E, 2, I, H] contiguous slices.
                            const auto step = interleave_gate_up ? 2 * stride : stride;
                            const auto up_offset = interleave_gate_up ? stride : rows_per_source * stride;
                            for (U64 i = 0; i < n; ++i) {
                                auto* dst = buffer.data() + i * expert_bytes;
                                const auto input_row = (e + i) * rows_per_source;
                                pack_rows(src, input_row, rows_per_source, k, dst, step);
                                pack_rows(other, input_row, rows_per_source, k, dst + up_offset, step);
                            }
                        }
                        out.write(job.offset + e * expert_bytes, buffer.data(), n * expert_bytes);
                        e += n;
                    }
                } catch (...) {
                    errors[t] = std::current_exception();
                }
            });
        }
    } // Join before inspecting errors or unmapping any source planes.
    for (const auto& error : errors) if (error) std::rethrow_exception(error);
}

struct AffineCursor {
    const char* packed;
    const char* scale;
    const char* bias;
    AffineCursor(SourceView src, U64 first)
        : packed(src.weight + first * 24), scale(src.scale + first * 2), bias(src.bias + first * 2) {}
    void advance() { packed += 24; scale += 2; bias += 2; }
};

Q3Block64 encode_q3_block(const AffineCursor& src) {
    Q3Block64 block{};
    block.scale_fp16 = std::bit_cast<std::uint16_t>(to_finite_half(bf16(src.scale), "Q3 scale"));
    block.bias_fp16 = std::bit_cast<std::uint16_t>(to_finite_half(bf16(src.bias), "Q3 bias"));
    std::memcpy(block.packed.data(), src.packed, sizeof(block.packed));
    return block;
}

struct Affine4Cursor {
    const char* packed;
    const char* scale;
    const char* bias;
    Affine4Cursor(SourceView src, U64 first)
        : packed(src.weight + first * 32), scale(src.scale + first * 2), bias(src.bias + first * 2) {}
    void advance() { packed += 32; scale += 2; bias += 2; }
};

// Compact sixteen pairs of 3-bit codes into twelve bytes in wire order.
void pack_q3_pairs(std::uint32_t* dst, uint8x16_t even, uint8x16_t odd) {
    const auto pairs = vorrq_u8(even, vshlq_n_u8(odd, 3));
    const auto words = vreinterpretq_u16_u8(pairs);
    const auto low_byte = vdupq_n_u16(0xff);
    const auto quads = vorrq_u16(vandq_u16(words, low_byte), vshrq_n_u16(vbicq_u16(words, low_byte), 2));
    const auto lanes = vreinterpretq_u32_u16(quads);
    const auto low_half = vdupq_n_u32(0xffff);
    const auto octets = vorrq_u32(vandq_u32(lanes, low_half), vshrq_n_u32(vbicq_u32(lanes, low_half), 4));
    // Each 32-bit lane now occupies 24 bits. Drop the unused fourth byte.
    constexpr uint8x16_t order = {0,1,2, 4,5,6, 8,9,10, 12,13,14, 255,255,255,255};
    const auto packed = vqtbl1q_u8(vreinterpretq_u8_u32(octets), order);
    std::memcpy(dst, &packed, 12);
}

struct RequantizedGroup {
    Half scale, bias;
    uint8x16_t table;
};

template<unsigned MaxCode>
RequantizedGroup requantize_q4_group(const PackedGroup4& g, const char* packed, bool mse) {
#pragma clang fp contract(off)
    static_assert(MaxCode == 3 || MaxCode == 7);
    if (!std::isfinite(g.scale) || !std::isfinite(g.bias)) fail("nonfinite Q4 expert affine group");
    const auto [min_w, max_w] = g.range();
    const float raw_scale = (max_w - min_w) / float(MaxCode);
    if (!std::isfinite(min_w) || !std::isfinite(max_w) || !std::isfinite(raw_scale))
        fail("nonfinite Q4 expert range");
    const auto encode = [&](float s, float b) {
        s = to_finite_half(s, "expert scale");
        b = to_finite_half(b, "expert bias");
        return std::tuple{s, b, s == 0 ? vdupq_n_u8(0) : g.code_table(s, b, MaxCode)};
    };
    auto params = std::pair{raw_scale, min_w};
    if (mse && max_w > min_w) {
        if constexpr (MaxCode == 3)
            params = packing::clipped_q2(packed, g.scale, g.bias, min_w, max_w, encode);
        else
            params = packing::clipped_q3(packed, g.scale, g.bias, min_w, max_w, encode);
    }
    const auto [s, b, table] = encode(params.first, params.second);
    return {static_cast<Half>(s), static_cast<Half>(b), table};
}

Q3Block64 requantize_q4_to_q3_block(const Affine4Cursor& src, bool mse) {
    const PackedGroup4 g(src.packed, src.scale, src.bias);
    const auto [s, b, table] = requantize_q4_group<7>(g, src.packed, mse);
    Q3Block64 block{};
    block.scale_fp16 = std::bit_cast<std::uint16_t>(s);
    block.bias_fp16 = std::bit_cast<std::uint16_t>(b);
    pack_q3_pairs(block.packed.data(), vqtbl1q_u8(table, g.lo0), vqtbl1q_u8(table, g.hi0));
    pack_q3_pairs(block.packed.data() + 3, vqtbl1q_u8(table, g.lo1), vqtbl1q_u8(table, g.hi1));
    return block;
}

void pack_q3_experts(SourceView src, SourceView other, const Job& job, const OutputFile& out,
                     bool interleave_gate_up, bool requant_from_q4, bool mse) {
    auto run_typed = [&](auto make_cursor, auto encode_fn) {
        pack_experts(src, other, job, out, interleave_gate_up,
            [&](SourceView input, U64 first, U64 count, U64 k, char* dst, U64 stride) {
                const auto groups = k / q3_block_elements;
                auto cur = make_cursor(input, first * groups);
                for (U64 r = 0; r < count; ++r) {
                    for (U64 g = 0; g < groups; ++g, cur.advance()) {
                        const auto block = encode_fn(cur);
                        std::memcpy(dst + r * stride + g * sizeof(block), &block, sizeof(block));
                    }
                }
            });
    };
    if (requant_from_q4) {
        run_typed([](SourceView s, U64 first) { return Affine4Cursor(s, first); },
                  [mse](const Affine4Cursor& cur) { return requantize_q4_to_q3_block(cur, mse); });
    } else {
        run_typed([](SourceView s, U64 first) { return AffineCursor(s, first); }, encode_q3_block);
    }
}

void pack_q2_experts(SourceView src, SourceView other, const Job& job, const OutputFile& out,
                     bool interleave_gate_up, bool mse) {
    pack_experts(src, other, job, out, interleave_gate_up,
        [mse](SourceView input, U64 first, U64 count, U64 k, char* dst, U64 stride) {
            const auto groups = k / q2_g64_elements;
            Affine4Cursor cur(input, first * groups);
            for (U64 r = 0; r < count; ++r) {
                auto* row = dst + r * stride;
                for (U64 i = 0; i < groups; ++i, cur.advance()) {
                    const PackedGroup4 g(cur.packed, cur.scale, cur.bias);
                    const auto [s, b, table] = requantize_q4_group<3>(g, cur.packed, mse);
                    std::uint8_t codes[64];
                    const uint8x16x2_t a{vqtbl1q_u8(table, g.lo0), vqtbl1q_u8(table, g.hi0)};
                    const uint8x16x2_t c{vqtbl1q_u8(table, g.lo1), vqtbl1q_u8(table, g.hi1)};
                    vst2q_u8(codes, a);
                    vst2q_u8(codes + 32, c);
                    packing::pack_q2_group(row + i * 16, codes);
                    store_pair(row + k / 4 + i * 4, s, b);
                }
            }
        });
}

template<unsigned Bits>
void decode_down_row(SourceView src, U64 r, float* row) {
#pragma clang fp contract(off)
    static_assert(Bits == 3 || Bits == 4);
    constexpr unsigned groups = 512 / 64;
    for (unsigned g = 0; g < groups; ++g) {
        const auto index = r * groups + g;
        const float s = bf16(src.scale + index * 2), b = bf16(src.bias + index * 2);
        const auto* packed = src.weight + index * (8 * Bits);
        // Eight codes occupy exactly Bits bytes, including across MLX word boundaries.
        for (unsigned i = 0; i < 8; ++i) {
            std::uint32_t word = 0;
            std::memcpy(&word, packed + i * Bits, Bits);
            for (unsigned j = 0; j < 8; ++j) {
                const auto code = (word >> (Bits * j)) & ((1u << Bits) - 1);
                *row++ = code * s + b;
            }
        }
    }
}

template<unsigned Bits>
void encode_down_row(const float* row, char* dst, bool mse) {
#pragma clang fp contract(off)
    static_assert(Bits >= 2 && Bits <= 4);
    constexpr unsigned group = Bits == 4 ? q4_g128_elements : q3_block_elements;
    constexpr unsigned max_code = (1u << Bits) - 1;
    for (unsigned g = 0; g < 512 / group; ++g, row += group) {
        const auto [lo, hi] = std::minmax_element(row, row + group);
        const float range = *hi - *lo;
        if (!std::isfinite(range)) fail("nonfinite FWHT expert range");
        std::uint8_t codes[group];
        const auto encode = [&](float s, float b) {
            s = to_finite_half(s, "FWHT scale");
            b = to_finite_half(b, "FWHT bias");
            for (unsigned i = 0; i < group; ++i)
                codes[i] = s == 0 ? 0 : static_cast<std::uint8_t>(
                    std::clamp(std::round((row[i] - b) / s), 0.f, float(max_code)));
            return std::pair{s, b};
        };
        auto params = std::pair{range / float(max_code), *lo};
        if (mse && range > 0) {
            // Rotation destroys the Q4 histogram: score all FP32 weights directly.
            params = packing::clipped_range<max_code>(*lo, *hi, [&](float scale, float bias) {
#pragma clang fp contract(off)
                return packing::rotated_group_error<max_code, group>(
                    row, to_finite_half(scale, "FWHT scale"), to_finite_half(bias, "FWHT bias"));
            });
        }
        const auto [s, b] = encode(params.first, params.second);
        if constexpr (Bits == 3) {
            Q3Block64 block{};
            block.scale_fp16 = std::bit_cast<std::uint16_t>(static_cast<Half>(s));
            block.bias_fp16 = std::bit_cast<std::uint16_t>(static_cast<Half>(b));
            for (unsigned i = 0; i < 2; ++i) {
                const auto pairs = vld2q_u8(codes + i * 32);
                pack_q3_pairs(block.packed.data() + 3 * i, pairs.val[0], pairs.val[1]);
            }
            std::memcpy(dst + g * sizeof(block), &block, sizeof(block));
        } else {
            auto* packed = dst + g * (group * Bits / 8);
            if constexpr (Bits == 2) packing::pack_q2_group(packed, codes);
            else for (unsigned i = 0; i < group; i += 2)
                packed[i / 2] = static_cast<char>(codes[i] | (codes[i + 1] << 4));
            store_pair(dst + 512 * Bits / 8 + g * 4, s, b);
        }
    }
}

void pack_fwht_down(SourceView src, const Job& job, const OutputFile& out, unsigned source_bits, bool mse) {
    if (job.shape.size() != 3 || job.shape.back() != 512 || job.second.weight)
        fail("--fwht-moe-down requires routed down_proj rows of width 512: " + job.name);
    const auto decode = source_bits == 4 ? decode_down_row<4> : decode_down_row<3>;
    const auto encode = job.dtype == DType::Q2_G64 ? encode_down_row<2> :
                        job.dtype == DType::Q3_G64 ? encode_down_row<3> : encode_down_row<4>;
    pack_experts(src, {}, job, out, false,
        [=](SourceView input, U64 first, U64 count, U64, char* dst, U64 stride) {
            float row[512];
            for (U64 r = 0; r < count; ++r) {
                decode(input, first + r, row);
                packing::fwht_512_normalized_inplace(row);
                for (float x : row) if (!std::isfinite(x)) fail("nonfinite FWHT expert weight");
                encode(row, dst + r * stride, mse);
            }
        });
}

struct ExpertOptions {
    unsigned source_bits;
    bool interleave_gate_up, mse, fwht_moe_down;
};

class Writer {
public:
    explicit Writer(ExpertOptions options) : experts_(options) {}

    void emit(SourceView src, const Job& job, const OutputFile& out, SourceView other = {}) {
        auto offset = job.offset;
        const auto values = product(job.shape);
        const auto [primary_bits, interleave_gate_up, mse, fwht_moe_down] = experts_;
        const unsigned source_bits = job.from_expert_catalog ? 3u : primary_bits;
        if (fwht_moe_down && job.name.ends_with(".mlp.experts.down_proj")) {
            pack_fwht_down(src, job, out, source_bits, mse);
            return;
        }
        if (job.dtype == DType::Q4_G128) {
            pack_experts(src, other, job, out, interleave_gate_up, pack_q4_g128_rows);
            return;
        }
        if (job.dtype == DType::Q2_G64) {
            pack_q2_experts(src, other, job, out, interleave_gate_up, mse);
            return;
        }
        if (job.dtype == DType::Q3_G64 && job.shape.size() == 3) {
            pack_q3_experts(src, other, job, out, interleave_gate_up, source_bits == 4, mse);
            return;
        }
        if (job.dtype == DType::Q4_G64) {
            pack_q4_g64(src, job.first_row, values / job.shape.back(), job.shape.back(), out, offset);
        } else if (!src.scale) {
            const bool fold = fold_one(job.name);
            const auto* p = src.weight;
            for (U64 done = 0; done < values;) {
                const auto n = std::min<U64>(half_.size(), values - done);
                for (U64 i = 0; i < n; ++i) {
                    const float x = bf16(p + 2 * i);
                    if (!std::isfinite(x)) fail("nonfinite BF16 weight: " + job.name);
                    half_[i] = to_finite_half(fold ? x - 1.0f : x, "BF16 weight");
                }
                flush(out, offset, half_.data(), n * sizeof(Half));
                p += 2 * n;
                done += n;
            }
        } else if (job.second.weight) {
            const auto experts = job.shape[0];
            const auto rows_per_source = job.shape[1] / 2;
            const auto blocks_per_row = job.shape[2] / q3_block_elements;
            const auto blocks_per_slice = rows_per_source * blocks_per_row;
            if (interleave_gate_up) {
                for (U64 e = 0; e < experts; ++e) {
                    pack_interleaved({src, e * blocks_per_slice}, {other, e * blocks_per_slice},
                                     rows_per_source, blocks_per_row, out, offset);
                }
            } else {
                for (U64 e = 0; e < experts; ++e) {
                    pack({src, e * blocks_per_slice}, blocks_per_slice, out, offset);
                    pack({other, e * blocks_per_slice}, blocks_per_slice, out, offset);
                }
            }
        } else {
            AffineCursor cursor(src, job.first_row * (job.shape.back() / q3_block_elements));
            if (job.dtype == DType::Q3_G64) pack(cursor, values / q3_block_elements, out, offset);
            else dequantize(cursor, values / q3_block_elements, out, offset);
        }
        if (offset - job.offset != job.bytes()) fail("output size mismatch for " + job.name);
    }

private:
    ExpertOptions experts_;
    static constexpr std::size_t chunk_blocks = 32768;
    std::vector<Q3Block64> q3_ = std::vector<Q3Block64>(chunk_blocks);
    std::vector<Half> half_ = std::vector<Half>(chunk_blocks * q3_block_elements);
    std::vector<char> q4_ = std::vector<char>(2 * 1024 * 1024);

    static void flush(const OutputFile& out, U64& offset, const void* p, std::size_t bytes) {
        out.write(offset, p, bytes);
        offset += bytes;
    }
    void pack_q4_g64(SourceView src, U64 first_row, U64 rows, U64 k, const OutputFile& out, U64& offset) {
        const auto packed_bytes = k / 2, groups = k / q4_g64_elements;
        const auto stride = q4_g64_row_bytes(k);
        const auto rows_per_chunk = q4_.size() / stride;
        if (!rows_per_chunk) fail("Q4_G64 row exceeds output buffer");
        const auto* packed = src.weight + first_row * packed_bytes;
        const auto* s = src.scale + first_row * groups * 2;
        const auto* b = src.bias + first_row * groups * 2;
        while (rows) {
            const auto n = std::min(rows, rows_per_chunk);
            auto* dst = q4_.data();
            for (U64 r = 0; r < n; ++r, dst += stride, packed += packed_bytes) {
                std::memcpy(dst, packed, packed_bytes);
                for (U64 g = 0; g < groups; ++g, s += 2, b += 2)
                    store_pair(dst + packed_bytes + 4 * g, bf16(s), bf16(b));
            }
            flush(out, offset, q4_.data(), n * stride);
            rows -= n;
        }
    }
    void pack(AffineCursor src, U64 remaining, const OutputFile& out, U64& offset) {
        while (remaining) {
            const auto n = std::min<U64>(remaining, q3_.size());
            for (U64 i = 0; i < n; ++i, src.advance()) q3_[i] = encode_q3_block(src);
            flush(out, offset, q3_.data(), n * sizeof(Q3Block64));
            remaining -= n;
        }
    }
    void pack_interleaved(AffineCursor gate, AffineCursor up, U64 rows_per_source, U64 blocks_per_row,
                          const OutputFile& out, U64& offset) {
        std::size_t filled = 0;
        auto push = [&](AffineCursor& cur) {
            for (U64 b = 0; b < blocks_per_row; ++b, cur.advance()) {
                if (filled == q3_.size()) {
                    flush(out, offset, q3_.data(), filled * sizeof(Q3Block64));
                    filled = 0;
                }
                q3_[filled++] = encode_q3_block(cur);
            }
        };
        for (U64 r = 0; r < rows_per_source; ++r) {
            push(gate);
            push(up);
        }
        if (filled) flush(out, offset, q3_.data(), filled * sizeof(Q3Block64));
    }
    void dequantize(AffineCursor src, U64 remaining, const OutputFile& out, U64& offset) {
        while (remaining) {
            const auto n = std::min<U64>(remaining, chunk_blocks);
            auto* dst = half_.data();
            for (U64 i = 0; i < n; ++i, src.advance()) {
                const float scale = bf16(src.scale), bias = bf16(src.bias);
                if (!std::isfinite(scale) || !std::isfinite(bias)) fail("nonfinite Q3 affine group");
                for (unsigned j = 0; j < 24; j += 12) {
                    const auto* p = src.packed + j;
                    const auto lo = load<U64>(p), hi = load<U64>(p + 4);
                    for (unsigned k = 0; k < 21; ++k)
                        *dst++ = to_finite_half(static_cast<float>((lo >> (3 * k)) & 7) * scale + bias, "Q3 weight");
                    for (unsigned k = 21; k < 32; ++k)
                        *dst++ = to_finite_half(static_cast<float>((hi >> (3 * k - 32)) & 7) * scale + bias, "Q3 weight");
                }
            }
            flush(out, offset, half_.data(), n * q3_block_elements * sizeof(Half));
            remaining -= n;
        }
    }
};

struct ConvertOptions {
    std::optional<bool> interleave_override;
    std::optional<bool> norm_topk_override;
    std::optional<fs::path> hybrid_q3_experts_dir;
    std::optional<fs::path> layer_precision_map;
    bool fwht_moe_down = false;
    bool requant_q3_experts = false;
    bool mse = false;
    bool skip_engram = false;
};

void convert(const fs::path& dir, const fs::path& q4m5, const std::optional<fs::path>& engram_path,
             const ConvertOptions& opts) {
    if (opts.layer_precision_map && opts.requant_q3_experts)
        fail("cannot combine --layer-precision-map with --requant-q3-experts");
    if (opts.requant_q3_experts && opts.hybrid_q3_experts_dir)
        fail("cannot combine --requant-q3-experts with --hybrid-q3-experts");
    if (opts.mse && !opts.requant_q3_experts && !opts.layer_precision_map && !opts.fwht_moe_down)
        fail("--mse/--clip-q3 requires --requant-q3-experts, --layer-precision-map or --fwht-moe-down");
    std::optional<LayerPrecisions> precisions;
    if (opts.layer_precision_map) precisions = read_layer_precisions(*opts.layer_precision_map);
    auto cfg = read_config(dir / "config.json");
    if (precisions && cfg.bits != 4) fail("--layer-precision-map requires a 4-bit primary MLX directory");
    if (opts.requant_q3_experts && cfg.bits != 4)
        fail("--requant-q3-experts requires a 4-bit primary MLX directory");
    if (opts.norm_topk_override) cfg.norm_topk_prob = *opts.norm_topk_override;
    const bool interleave_gate_up = opts.interleave_override.value_or(cfg.bits == 4);
    const Catalog catalog(dir);
    for (const auto& shard : catalog.paths)
        if (fs::exists(shard.string() + ".aria2")) fail("shard download still has an aria2 resume file: " + shard.string());

    std::optional<Catalog> expert_catalog;
    if (opts.hybrid_q3_experts_dir) {
        if (cfg.bits != 4) fail("--hybrid-q3-experts requires a 4-bit primary MLX directory");
        const auto expert_cfg = read_config(*opts.hybrid_q3_experts_dir / "config.json");
        if (expert_cfg.bits != 3) fail("--hybrid-q3-experts directory must be a 3-bit MLX checkpoint");
        expert_catalog.emplace(*opts.hybrid_q3_experts_dir);
        for (const auto& shard : expert_catalog->paths)
            if (fs::exists(shard.string() + ".aria2")) fail("shard download still has an aria2 resume file: " + shard.string());
    }

    auto jobs = weight_jobs(catalog, cfg.bits, expert_catalog ? &*expert_catalog : nullptr,
                            opts.requant_q3_experts, precisions);
    std::optional<EngramHeader> engram_head;
    if (!opts.skip_engram) engram_head = add_engram_jobs(catalog, jobs, cfg);
    const auto manifest = layout(jobs, cfg, interleave_gate_up, opts.fwht_moe_down);

    OutputFile weights(q4m5);
    std::optional<OutputFile> rows;
    if (!opts.skip_engram) rows.emplace(*engram_path);
    weights.write(0, &manifest.header, sizeof(manifest.header));
    weights.write(manifest.header.directory_offset, manifest.entries.data(), manifest.entries.size() * sizeof(TensorDirectoryEntry));
    if (rows) rows->write(0, &*engram_head, sizeof(*engram_head));
    Writer writer({cfg.bits, interleave_gate_up, opts.mse, opts.fwht_moe_down});
    using Clock = std::chrono::steady_clock;
    std::chrono::duration<double> expert_time{};
    auto next = jobs.begin();
    while (next != jobs.end()) {
        const bool is_exp_cat = next->from_expert_catalog;
        const auto& cat = is_exp_cat ? *expert_catalog : catalog;
        const auto shard = next->first.weight->shard;
        const InputFile file(cat.paths[shard]);
        std::cerr << "Packing " << (is_exp_cat ? "[3-bit experts] " : "") << file.path.filename().string() << '\n';
        for (; next != jobs.end() && next->from_expert_catalog == is_exp_cat && next->first.weight->shard == shard; ++next) {
            // Unmap after each job; a single Engram head reads at most ~720 MB of input.
            const auto start = Clock::now();
            const MappedSource first(next->first, cat, shard, file);
            if (next->second.weight) {
                // Gate and up planes can live in different shards.
                const MappedSource second(next->second, cat, shard, file);
                writer.emit(first.view, *next, weights, second.view);
            } else {
                writer.emit(first.view, *next, next->engram ? *rows : weights);
            }
            if (next->dtype == DType::Q4_G128 || next->dtype == DType::Q2_G64 ||
                (next->dtype == DType::Q3_G64 && next->shape.size() == 3))
                expert_time += Clock::now() - start;
        }
    }
    weights.finish(manifest.header.file_bytes);
    if (rows) rows->finish(engram_head->file_bytes);
    weights.keep();
    if (rows) rows->keep();
    if (precisions) std::cerr << "Per-layer expert packing: " << expert_time.count() << " s\n";
    else if (expert_catalog || opts.requant_q3_experts) std::cerr << "Hybrid Q3_G64 expert packing: " << expert_time.count() << " s\n";
    else if (cfg.bits == 4) std::cerr << "Q4_G128 expert packing: " << expert_time.count() << " s\n";
    std::cerr << "Wrote " << manifest.entries.size() << " tensors (" << manifest.header.file_bytes
              << " bytes, norm_topk_prob=" << (cfg.norm_topk_prob ? "true" : "false")
              << ", interleave_gate_up=" << (interleave_gate_up ? "true" : "false")
              << (opts.fwht_moe_down ? ", fwht_moe_down=true" : "")
              << (precisions ? ", experts=per-layer" : (expert_catalog || opts.requant_q3_experts) ? ", experts=Q3_G64" : "")
              << ") to " << q4m5;
    if (engram_head) std::cerr << " and " << engram_head->file_bytes << " bytes to " << *engram_path;
    std::cerr << '\n';
}

void print_usage() {
    std::cerr << "Usage: pack_mlx_qwen4 [--interleave-gate-up | --no-interleave-gate-up] "
                 "[--norm-topk-prob | --no-norm-topk-prob] "
                 "[--hybrid-q3-experts <3bit_mlx_dir>] [--requant-q3-experts | --layer-precision-map <json_path>] "
                 "[--fwht-moe-down] [--mse | --clip-q3] [--skip-engram] <mlx_dir> <out.q4m5> [<out.engram>]\n"
                 "  --layer-precision-map: 4-bit MLX input; set each routed layer 0..39 to q2, q3 or q4.\n"
                 "  --hybrid-q3-experts: use the 3-bit source only for Q3 layers if a map is supplied.\n"
                 "  --fwht-moe-down: rotate routed down_proj rows before quantization.\n"
                 "  --mse (alias --clip-q3): clip Q4-to-Q2/Q3 groups and rotated down_proj groups.\n";
}
} // namespace

int main(int argc, char** argv) {
    ConvertOptions opts{};
    std::vector<const char*> positional;
    bool end_of_options = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (!end_of_options && arg == "--") {
            end_of_options = true;
            continue;
        }
        if (!end_of_options && arg == "--interleave-gate-up") {
            opts.interleave_override = true;
            continue;
        }
        if (!end_of_options && arg == "--no-interleave-gate-up") {
            opts.interleave_override = false;
            continue;
        }
        if (!end_of_options && arg == "--norm-topk-prob") {
            opts.norm_topk_override = true;
            continue;
        }
        if (!end_of_options && arg == "--no-norm-topk-prob") {
            opts.norm_topk_override = false;
            continue;
        }
        if (!end_of_options && arg == "--skip-engram") {
            opts.skip_engram = true;
            continue;
        }
        if (!end_of_options && arg == "--layer-precision-map") {
            if (i + 1 >= argc || std::string_view(argv[i + 1]).starts_with("--")) {
                std::cerr << "Missing JSON path for --layer-precision-map\n";
                print_usage();
                return 2;
            }
            opts.layer_precision_map = fs::path(argv[++i]);
            continue;
        }
        if (!end_of_options && arg == "--fwht-moe-down") {
            opts.fwht_moe_down = true;
            continue;
        }
        if (!end_of_options && (arg == "--mse" || arg == "--clip-q3")) {
            opts.mse = true;
            continue;
        }
        if (!end_of_options && arg == "--requant-q3-experts") {
            opts.requant_q3_experts = true;
            continue;
        }
        if (!end_of_options && arg == "--hybrid-q3-experts") {
            if (i + 1 >= argc) {
                std::cerr << "Missing directory argument for --hybrid-q3-experts\n";
                print_usage();
                return 2;
            }
            opts.hybrid_q3_experts_dir = fs::path(argv[++i]);
            continue;
        }
        if (!end_of_options && arg.starts_with('-')) {
            std::cerr << "Unknown option: " << arg << '\n';
            print_usage();
            return 2;
        }
        positional.push_back(argv[i]);
    }
    const std::size_t expected_args = opts.skip_engram ? 2 : 3;
    if (positional.size() != expected_args) {
        print_usage();
        return 2;
    }
    try {
        std::optional<fs::path> engram_path;
        if (!opts.skip_engram) engram_path = fs::path(positional[2]);
        convert(positional[0], positional[1], engram_path, opts);
    } catch (const std::exception& e) {
        std::cerr << "pack_mlx_qwen4: " << e.what() << '\n';
        return 1;
    }
    return 0;
}

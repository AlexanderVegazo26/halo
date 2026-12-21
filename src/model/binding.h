#pragma once
// Private to src/model: hyperparameter reading and tensor binding shared by the per-architecture
// loaders (model.cpp for qwen35, qwen4.cpp for qwen4exp). Every failure names the file and the
// key or tensor.

#include <array>
#include <charconv>
#include <cstdint>
#include <format>
#include <initializer_list>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "halo/core/error.h"
#include "halo/model/model.h"

namespace halo::model::binding {

inline constexpr std::uint32_t kMaxDim = 1u << 24;  // sanity cap for any single hparam dimension
inline constexpr std::uint32_t kMaxBlocks = 4096;

inline bool is_vision_tensor(std::string_view n) noexcept {
    return n.starts_with("v.") || n.starts_with("mm.") || n.starts_with("vision") || n.starts_with("clip.") ||
           n.starts_with("mmproj");
}

class KeyReader {
public:
    KeyReader(const GgufFile& f, std::string_view arch, std::vector<std::string>& warnings)
        : f_(f), arch_(arch), warnings_(warnings) {}

    [[nodiscard]] std::string key(std::string_view k) const { return std::format("{}.{}", arch_, k); }

    std::uint32_t req_u32(std::string_view k) const {
        const auto v = f_.get_u32(key(k));
        if (!v) throw_error(ErrorCode::Model, "{}: missing required key {}", f_.source(), key(k));
        return *v;
    }
    std::uint32_t opt_u32(std::string_view k, std::uint32_t def, bool warn) const {
        const auto v = f_.get_u32(key(k));
        if (!v && warn) warnings_.push_back(std::format("{} absent; using default {}", key(k), def));
        return v.value_or(def);
    }
    float req_f32(std::string_view k) const {
        const auto v = f_.get_float(key(k));
        if (!v) throw_error(ErrorCode::Model, "{}: missing required key {}", f_.source(), key(k));
        return static_cast<float>(*v);
    }
    float opt_f32(std::string_view k, float def) const {
        const auto v = f_.get_float(key(k));
        if (!v) warnings_.push_back(std::format("{} absent; using default {}", key(k), def));
        return v ? static_cast<float>(*v) : def;
    }
    const GgufFile& file() const { return f_; }

private:
    const GgufFile& f_;
    std::string_view arch_;
    std::vector<std::string>& warnings_;
};

inline void check_dim(const GgufFile& f, std::string_view what, std::uint64_t v, std::uint64_t lo = 1,
               std::uint64_t hi = kMaxDim) {
    if (v < lo || v > hi) {
        throw_error(ErrorCode::Model, "{}: {} = {} out of range [{}, {}]", f.source(), what, v, lo, hi);
    }
}

inline std::uint32_t mul32(const GgufFile& f, std::string_view what, std::uint64_t a, std::uint64_t b) {
    const std::uint64_t p = a * b;  // both <= 2^24, cannot overflow uint64
    if (p > kMaxDim * 16ull) {
        throw_error(ErrorCode::Model, "{}: derived {} = {} x {} is implausibly large", f.source(), what, a, b);
    }
    return static_cast<std::uint32_t>(p);
}

// Integer-or-bool array element as int64.
inline std::int64_t array_int(const GgufArray& a, std::size_t i) {
    switch (a.elem_type) {
        case GgufType::Bool: return a.bools[i];
        case GgufType::U8:
        case GgufType::U16:
        case GgufType::U32:
        case GgufType::U64: return static_cast<std::int64_t>(a.uints[i] > 0x7FFFFFFFu ? 0x7FFFFFFFu : a.uints[i]);
        case GgufType::I8:
        case GgufType::I16:
        case GgufType::I32:
        case GgufType::I64: return a.ints[i];
        default: return 0;
    }
}

inline bool is_int_or_bool(GgufType t) noexcept {
    return t == GgufType::Bool || t == GgufType::U8 || t == GgufType::U16 || t == GgufType::U32 ||
           t == GgufType::U64 || t == GgufType::I8 || t == GgufType::I16 || t == GgufType::I32 ||
           t == GgufType::I64;
}

enum class Policy { Matrix, Vector };  // Vector: small fp tensors (norms, biases, conv, ssm_a)

class TensorBinder {
public:
    TensorBinder(const GgufFile& f, std::set<std::string>& consumed) : files_{&f}, consumed_(consumed) {}
    /// Tensors spread over the shards of one model; names are unique across them (open_shards).
    TensorBinder(std::vector<const GgufFile*> files, std::set<std::string>& consumed)
        : files_(std::move(files)), consumed_(consumed) {}

    WeightRef bind(const std::string& name, std::initializer_list<std::int64_t> shape, Policy p, bool required) {
        const GgufFile* file = files_.front();
        const GgufTensorInfo* t = nullptr;
        for (const GgufFile* f : files_) {
            t = f->find_tensor(name);
            if (t != nullptr) {
                file = f;
                break;
            }
        }
        if (t == nullptr) {
            if (required) throw_error(ErrorCode::Model, "{}: missing tensor '{}'", file->source(), name);
            return {};
        }
        consumed_.insert(name);
        std::array<std::int64_t, 4> want{1, 1, 1, 1};
        std::size_t i = 0;
        for (std::int64_t d : shape) want[i++] = d;
        if (t->ne != want) {
            throw_error(ErrorCode::Model, "{}: tensor '{}' has shape {} but hparams require {}", file->source(), name,
                        shape_str(t->ne), shape_str(want));
        }
        if (p == Policy::Vector) {
            if (t->type != DType::F32 && t->type != DType::F16 && t->type != DType::BF16) {
                throw_error(ErrorCode::Model, "{}: tensor '{}' has dtype {}; expected F32/F16/BF16 for this tensor",
                            file->source(), name, traits(t->type).name);
            }
        } else if (!dequant_supported(t->type)) {
            throw_error(ErrorCode::Unsupported, "{}: tensor '{}' has dtype {}, which HALO cannot dequantize",
                        file->source(), name, traits(t->type).name);
        }
        return {file, t};
    }

private:
    static std::string shape_str(const std::array<std::int64_t, 4>& ne) {
        std::string s = "[";
        std::size_t n = 4;
        while (n > 1 && ne[n - 1] == 1) --n;
        for (std::size_t i = 0; i < n; ++i) s += std::format("{}{}", i ? ", " : "", ne[i]);
        return s + "]";
    }

    std::vector<const GgufFile*> files_;
    std::set<std::string>& consumed_;
};

inline std::string blk(std::uint32_t il, std::string_view suffix) { return std::format("blk.{}.{}", il, suffix); }

// Parses "blk.<N>." prefixes; returns nullopt for non-block tensors.
inline std::optional<std::uint64_t> block_index(std::string_view name) {
    if (!name.starts_with("blk.")) return std::nullopt;
    name.remove_prefix(4);
    std::uint64_t v = 0;
    const auto [p, ec] = std::from_chars(name.data(), name.data() + name.size(), v);
    if (ec != std::errc{} || p == name.data() || p == name.data() + name.size() || *p != '.') return std::nullopt;
    return v;
}

inline void check_tokenizer(const GgufFile& f, std::vector<std::string>& warnings, std::int64_t n_vocab) {
    const GgufArray* tokens = f.get_array("tokenizer.ggml.tokens");
    if (tokens != nullptr && tokens->elem_type != GgufType::String) {
        throw_error(ErrorCode::Model, "{}: tokenizer.ggml.tokens must be a string array", f.source());
    }
    if (const GgufArray* merges = f.get_array("tokenizer.ggml.merges");
        merges != nullptr && merges->elem_type != GgufType::String) {
        throw_error(ErrorCode::Model, "{}: tokenizer.ggml.merges must be a string array", f.source());
    }
    if (const GgufArray* tt = f.get_array("tokenizer.ggml.token_type"); tt != nullptr) {
        if (tt->elem_type != GgufType::I32 && tt->elem_type != GgufType::I64 && tt->elem_type != GgufType::I8 &&
            tt->elem_type != GgufType::I16) {
            throw_error(ErrorCode::Model, "{}: tokenizer.ggml.token_type must be a signed integer array", f.source());
        }
        if (tokens != nullptr && tt->size() != tokens->size()) {
            throw_error(ErrorCode::Model, "{}: tokenizer.ggml.token_type has {} entries for {} tokens", f.source(),
                        tt->size(), tokens->size());
        }
    }
    (void)f.get_string("tokenizer.ggml.model");
    (void)f.get_string("tokenizer.ggml.pre");
    (void)f.get_string("tokenizer.chat_template");
    (void)f.get_bool("tokenizer.ggml.add_bos_token");
    (void)f.get_bool("tokenizer.ggml.add_eos_token");
    for (const char* k : {"tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id",
                          "tokenizer.ggml.padding_token_id", "tokenizer.ggml.unknown_token_id"}) {
        const auto id = f.get_u32(k);
        if (id && tokens != nullptr && *id >= tokens->size()) {
            throw_error(ErrorCode::Model, "{}: {} = {} is outside the {}-token vocabulary", f.source(), k, *id,
                        tokens->size());
        }
    }
    if (tokens != nullptr && n_vocab > 0 && static_cast<std::int64_t>(tokens->size()) != n_vocab) {
        warnings.push_back(std::format("tokenizer has {} tokens but token_embd has {} rows", tokens->size(), n_vocab));
    }
}

}  // namespace halo::model::binding

// Paged-history and lookup operators (WS-F2 V2): GET_ROWS, KV write and ATTENTION over the
// kv_cache pool layout, plus their device status words. Host side: validate every view
// (ops_internal.h), check aliasing, zero the status word, record one dispatch.
// Semantics: tensor::dequantize_row, kv_cache::SequenceKv::write, cpu::attention_gqa (ops.h).

#include <array>
#include <cmath>
#include <format>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "halo/backends/vulkan/buffer.h"
#include "halo/backends/vulkan/context.h"
#include "halo/backends/vulkan/ops.h"
#include "halo/core/error.h"
#include "ops_internal.h"
#include "vk_util.h"

namespace halo::vulkan {

using detail::Access;
using detail::checked_add;
using detail::checked_mul;
using detail::k_f32;
using detail::operand;
using detail::Operand;
using detail::require_disjoint;
using detail::status_operand;
using detail::to_u32;
using detail::zero_status;

namespace {

constexpr std::uint32_t k_rows_wg = 256;

constexpr std::uint32_t k_max_head_dim = 256;       // attention.comp MAX_HD
constexpr std::uint32_t k_attn_dims_per_thread = 4;  // attention.comp DIMS

/// Pool geometry shared by kv_write and attention (ops.h "The paged KV pool"). All sizes are in
/// 32-bit words; for the fp32 pool a word is one float, so block_floats == block_words.
struct PoolGeometry {
    std::uint32_t block_floats = 0;  ///< words per block (n_layers * 2 * block_tokens * row_words)
    std::uint32_t layer_off = 0;     ///< words before `layer` inside a block
    std::uint32_t row_words = 0;     ///< words of one K (or V) row in the pool's format
};

/// Words of one K (or V) row of kv_dim elements. F16 needs an even kv_dim, Q8 a multiple of 32
/// (ops.h); attention additionally needs whole heads on those boundaries (checked there).
std::uint64_t kv_row_words(KvType type, std::uint64_t kv_dim, std::string_view op) {
    switch (type) {
        case KvType::F32: return kv_dim;
        case KvType::F16:
            HALO_CHECK(kv_dim % 2 == 0, ErrorCode::Unsupported, "{}: an fp16 KV pool needs an even kv_dim, got {}", op, kv_dim);
            return kv_dim / 2;
        case KvType::Q8:
            HALO_CHECK(kv_dim % 32 == 0, ErrorCode::Unsupported,
                       "{}: a Q8 KV pool needs a kv_dim that is a multiple of 32, got {}", op, kv_dim);
            return kv_dim / 32 * 9;
    }
    throw_error(ErrorCode::Kernel, "{}: unknown KV type {}", op, static_cast<std::uint32_t>(type));
}

PoolGeometry pool_geometry(std::uint32_t n_layers, std::uint32_t layer, std::uint32_t block_tokens,
                           std::uint64_t kv_dim, KvType type, std::string_view op) {
    HALO_CHECK(n_layers > 0 && layer < n_layers, ErrorCode::Kernel, "{}: layer {} outside [0, {})", op, layer,
               n_layers);
    HALO_CHECK(block_tokens > 0 && kv_dim > 0, ErrorCode::Kernel, "{}: block_tokens {} / kv_dim {} must be > 0", op,
               block_tokens, kv_dim);
    const std::uint64_t row_words = kv_row_words(type, kv_dim, op);
    const std::uint64_t kv_block = checked_mul(checked_mul(2, std::uint64_t{block_tokens}, op), row_words, op);
    PoolGeometry g;
    g.block_floats = to_u32(checked_mul(kv_block, n_layers, op), std::format("{} block words", op));
    g.layer_off = static_cast<std::uint32_t>(kv_block * layer);  // < block_floats
    g.row_words = static_cast<std::uint32_t>(row_words);
    return g;
}

/// Shader name of a kv_write / attention variant for a pool format.
std::string kv_shader(std::string_view op, KvType type) {
    switch (type) {
        case KvType::F32: return std::string(op);
        case KvType::F16: return std::string(op) + "_f16";
        case KvType::Q8: return std::string(op) + "_q8";
    }
    throw_error(ErrorCode::Kernel, "{}: unknown KV type {}", op, static_cast<std::uint32_t>(type));
}

/// The whole pool is bound as one descriptor with 32-bit float indices; a larger pool is a
/// limit of this backend (Error(Unsupported), ADR-001 §5.5), not a shape error.
Operand pool_operand(const BufferView& v, std::uint32_t n_blocks, std::uint32_t block_floats, std::uint64_t align,
                     const DeviceInfo& info, std::string_view op) {
    HALO_CHECK(n_blocks > 0, ErrorCode::Kernel, "{}: n_pool_blocks is 0", op);
    const std::uint64_t bytes = checked_mul(checked_mul(std::uint64_t{n_blocks}, block_floats, op), k_f32, op);
    const std::uint64_t bound = checked_add(bytes, v.offset % align, op);
    HALO_CHECK(bound <= info.max_storage_buffer_range && bound / k_f32 <= 0xFFFFFFFFull, ErrorCode::Unsupported,
               "{}: the KV pool ({} bytes) exceeds this backend's limit: one descriptor of at most "
               "maxStorageBufferRange ({} bytes) and 2^32 floats",
               op, bytes, info.max_storage_buffer_range);
    return operand(v, n_blocks, std::uint64_t{block_floats} * k_f32, Access::Floats, align, op, "kv_pool");
}

/// Block-table view covering history rows [0, rows_end).
Operand table_operand(const BufferView& v, std::uint64_t rows_end, std::uint32_t block_tokens, std::uint64_t align,
                      std::string_view op) {
    const std::uint64_t entries = (rows_end + block_tokens - 1) / block_tokens;
    return operand(v, 1, entries * 4, Access::Floats, align, op, "block_table");
}


}  // namespace

std::uint32_t read_status(const Buffer& status, std::uint64_t offset) {
    std::array<std::uint32_t, 1> w{};
    status.download(std::span<std::uint32_t>(w), offset);
    return w[0];
}

void check_status(std::uint32_t word, std::string_view op) {
    if (word == 0) return;
    std::string what;
    if ((word & k_status_bad_block) != 0) what += " bad-block (a block-table entry >= n_pool_blocks)";
    if ((word & k_status_bad_index) != 0) what += " bad-index (a row id or rope position outside its table, a KV write row at or past rows_cap, an attention length past rows_cap, or a GDN/conv ring live index >= p)";
    if ((word & ~(k_status_bad_block | k_status_bad_index)) != 0) what += " unknown bits";
    throw_error(ErrorCode::Kernel, "{}: device status 0x{:x}:{}", op, word, what);
}

void Ops::get_rows(Stream& stream, const GetRowsArgs& a) {
    constexpr std::string_view op = "get_rows";
    HALO_CHECK(a.n_rows > 0 && a.cols > 0 && a.n_ids > 0, ErrorCode::Kernel, "{}: empty shape rows={} cols={} ids={}",
               op, a.n_rows, a.cols, a.n_ids);
    const std::string shader = detail::weight_shader("get_rows", a.wtype);
    const std::uint64_t row_bytes = matvec_row_bytes(a.wtype, a.cols);
    const std::uint64_t align = ctx_->info().min_storage_buffer_offset_alignment;
    const Operand ow = operand(a.w, a.n_rows, row_bytes, a.wtype == DType::F32 ? Access::Floats : Access::Words, align,
                               op, "w");
    const Operand oi = operand(a.ids, 1, std::uint64_t{a.n_ids} * 4, Access::Floats, align, op, "ids");
    const Operand oo = operand(a.out, a.n_ids, std::uint64_t{a.cols} * k_f32, Access::Floats, align, op, "out");
    const Operand os = status_operand(a.status, align, op);
    require_disjoint(oo, "out", {{&ow, "w"}, {&oi, "ids"}, {&os, "status"}}, op);
    require_disjoint(os, "status", {{&ow, "w"}, {&oi, "ids"}}, op);
    struct Push {
        std::uint32_t n_rows, cols, n_ids, w_off, w_stride, ids_off, o_off, o_stride, st_off, row_base, slab_rows, flag_bad;
    };
    const Kernel& k = kernel(shader, 4, sizeof(Push), {{0, k_rows_wg}}, {k_rows_wg, 1, 1});
    const DeviceInfo& info = ctx_->info();
    const GroupCount groups = grid_1d(a.n_ids, info.max_workgroup_count[0], info.max_workgroup_count[1]);
    // A table larger than one binding (e.g. the 248320-row embedding on a device with a small
    // maxStorageBufferRange) is gathered slab by slab: each dispatch binds rows
    // [row_base, row_base + slab_rows) and writes the ids that fall into them.
    const std::uint64_t limit = detail::binding_limit(options_, info);
    const std::uint64_t per =
        ow.binding.range > limit ? detail::rows_per_slab(limit, align, ow.stride * (a.wtype == DType::F32 ? k_f32 : 1),
                                                         row_bytes, op)
                                 : a.n_rows;
    const std::uint64_t ws = a.n_rows == 1 || a.w.row_stride == 0 ? row_bytes : a.w.row_stride;
    // Validate every slab binding before recording anything.
    std::vector<Operand> slabs;
    for (std::uint64_t r0 = 0; r0 < a.n_rows; r0 += per) {
        const std::uint64_t n = std::min<std::uint64_t>(per, a.n_rows - r0);
        slabs.push_back(per == a.n_rows ? ow
                                        : operand(BufferView(*a.w.buffer, a.w.offset + r0 * ws, (n - 1) * ws + row_bytes, ws),
                                                  n, row_bytes, a.wtype == DType::F32 ? Access::Floats : Access::Words,
                                                  align, op, "w (slab)"));
    }
    zero_status(stream, a.status);
    for (std::size_t si = 0; si < slabs.size(); ++si) {
        const std::uint64_t r0 = si * per;
        const std::uint32_t n = static_cast<std::uint32_t>(std::min<std::uint64_t>(per, a.n_rows - r0));
        const Push push{a.n_rows, a.cols,    a.n_ids,  slabs[si].off, slabs[si].stride, oi.off,
                        oo.off,   oo.stride, os.off,   static_cast<std::uint32_t>(r0),  n,  si == 0 ? 1u : 0u};
        const std::array bindings{slabs[si].binding, oi.binding, oo.binding, os.binding};
        stream.dispatch(k, bindings, push, groups, 0b1100);  // out + status written
    }
}

void Ops::kv_write(Stream& stream, const KvWriteArgs& a) {
    constexpr std::string_view op = "kv_write";
    HALO_CHECK(a.n_tokens > 0, ErrorCode::Kernel, "{}: n_tokens is 0", op);
    const PoolGeometry g = pool_geometry(a.n_layers, a.layer, a.block_tokens, a.kv_dim, a.kv_type, op);
    const DeviceInfo& info = ctx_->info();
    const std::uint64_t align = info.min_storage_buffer_offset_alignment;
    // Replayable form: the start row is read on the device and the table covers rows_cap rows;
    // the shader flags (k_status_bad_index) a row at or past rows_cap instead of reading past it.
    const bool device_start = !a.start_row.empty();
    HALO_CHECK(device_start == (a.rows_cap > 0), ErrorCode::Kernel,
               "{}: start_row and rows_cap go together (start_row {}, rows_cap {})", op,
               device_start ? "set" : "empty", a.rows_cap);
    HALO_CHECK(!device_start || a.start == 0, ErrorCode::Kernel,
               "{}: with start_row the start is read on the device; start must be 0, got {}", op, a.start);
    const std::uint64_t rows_end =
        device_start ? std::uint64_t{a.rows_cap} : checked_add(std::uint64_t{a.start}, a.n_tokens, op);
    (void)to_u32(rows_end, "kv_write history row");
    const Operand op_pool = pool_operand(a.kv_pool, a.n_pool_blocks, g.block_floats, align, info, op);
    const Operand ot = table_operand(a.block_table, rows_end, a.block_tokens, align, op);
    const std::uint64_t row = std::uint64_t{a.kv_dim} * k_f32;
    const Operand ok = operand(a.k, a.n_tokens, row, Access::Floats, align, op, "k");
    const Operand ov = operand(a.v, a.n_tokens, row, Access::Floats, align, op, "v");
    const Operand os = status_operand(a.status, align, op);
    // Without start_row the table is bound again in the (unread) start slot.
    const Operand ost = device_start ? operand(a.start_row, 1, 4, Access::Floats, align, op, "start_row") : ot;
    require_disjoint(op_pool, "kv_pool", {{&ot, "block_table"}, {&ok, "k"}, {&ov, "v"}, {&os, "status"}}, op);
    require_disjoint(os, "status", {{&ot, "block_table"}, {&ok, "k"}, {&ov, "v"}}, op);
    if (device_start) require_disjoint(ost, "start_row", {{&op_pool, "kv_pool"}, {&os, "status"}}, op);
    const std::uint32_t start_off = device_start ? ost.off : 0u;
    if (a.kv_type != KvType::F32) {
        // Quantized pool (fp16 / Q8): its own shader; the push block carries row_words.
        struct QPush {
            std::uint32_t n_pool_blocks, block_words, layer_off, bt, kv_dim, row_words, start, n_tokens, pool_off, tab_off,
                k_off, k_stride, v_off, v_stride, st_off, start_off, rows_cap;
        } qpush{a.n_pool_blocks, g.block_floats, g.layer_off, a.block_tokens, a.kv_dim,   g.row_words, a.start, a.n_tokens,
                op_pool.off,     ot.off,         ok.off,      ok.stride,      ov.off,     ov.stride,   os.off,  start_off,
                a.rows_cap};
        const Kernel& qk = kernel(kv_shader("kv_write", a.kv_type), 6, sizeof(QPush), {{0, k_rows_wg}}, {k_rows_wg, 1, 1});
        const std::array qbindings{op_pool.binding, ot.binding, ok.binding, ov.binding, os.binding, ost.binding};
        const GroupCount qgroups = grid_1d(a.n_tokens, info.max_workgroup_count[0], info.max_workgroup_count[1]);
        zero_status(stream, a.status);
        stream.dispatch(qk, qbindings, qpush, qgroups, 0b10001);  // pool + status written
        return;
    }
    struct Push {
        std::uint32_t n_pool_blocks, block_floats, layer_off, bt, kv_dim, start, n_tokens, pool_off, tab_off, k_off,
            k_stride, v_off, v_stride, st_off, start_off, rows_cap;
    } push{a.n_pool_blocks, g.block_floats, g.layer_off, a.block_tokens, a.kv_dim,  a.start, a.n_tokens,
           op_pool.off,     ot.off,         ok.off,      ok.stride,      ov.off,    ov.stride, os.off,
           start_off,       a.rows_cap};
    const Kernel& k = kernel("kv_write", 6, sizeof(Push), {{0, k_rows_wg}}, {k_rows_wg, 1, 1});
    const std::array bindings{op_pool.binding, ot.binding, ok.binding, ov.binding, os.binding, ost.binding};
    const GroupCount groups = grid_1d(a.n_tokens, info.max_workgroup_count[0], info.max_workgroup_count[1]);
    zero_status(stream, a.status);
    stream.dispatch(k, bindings, push, groups, 0b10001);  // pool + status written
}

void Ops::attention(Stream& stream, const AttentionArgs& a) {
    constexpr std::string_view op = "attention";
    HALO_CHECK(a.n_tokens > 0 && a.n_head > 0 && a.n_kv_head > 0 && a.head_dim > 0 && a.n_head % a.n_kv_head == 0,
               ErrorCode::Kernel, "{}: bad shape T={} n_head={} n_kv_head={} head_dim={}", op, a.n_tokens, a.n_head,
               a.n_kv_head, a.head_dim);
    const std::uint32_t wg = options_.attention_workgroup;
    HALO_CHECK(a.head_dim <= k_max_head_dim && a.head_dim <= k_attn_dims_per_thread * wg, ErrorCode::Unsupported,
               "{}: head_dim {} exceeds this backend's limit (<= {} and <= {} * attention_workgroup {})", op,
               a.head_dim, k_max_head_dim, k_attn_dims_per_thread, wg);
    HALO_CHECK(std::isfinite(a.scale), ErrorCode::Kernel, "{}: scale must be finite", op);
    const std::uint32_t qhs = a.q_head_stride == 0 ? a.head_dim : a.q_head_stride;
    HALO_CHECK(qhs >= a.head_dim, ErrorCode::Kernel, "{}: q_head_stride {} < head_dim {}", op, qhs, a.head_dim);
    const std::uint64_t kv_dim = checked_mul(std::uint64_t{a.n_kv_head}, a.head_dim, op);
    // A quantized head must start on a word (fp16) / 32-element group (Q8) boundary in its row.
    HALO_CHECK(a.kv_type != KvType::F16 || a.head_dim % 2 == 0, ErrorCode::Unsupported,
               "{}: an fp16 KV pool needs an even head_dim, got {}", op, a.head_dim);
    HALO_CHECK(a.kv_type != KvType::Q8 || a.head_dim % 32 == 0, ErrorCode::Unsupported,
               "{}: a Q8 KV pool needs a head_dim that is a multiple of 32, got {}", op, a.head_dim);
    const PoolGeometry g = pool_geometry(a.n_layers, a.layer, a.block_tokens, kv_dim, a.kv_type, op);
    const DeviceInfo& info = ctx_->info();
    const std::uint64_t align = info.min_storage_buffer_offset_alignment;
    // Replayable form: q_offset is read on the device and the table covers rows_cap rows; the
    // shader flags (k_status_bad_index) a length past rows_cap instead of reading past it.
    const bool device_qoff = !a.q_offset_word.empty();
    HALO_CHECK(device_qoff == (a.rows_cap > 0), ErrorCode::Kernel,
               "{}: q_offset_word and rows_cap go together (q_offset_word {}, rows_cap {})", op,
               device_qoff ? "set" : "empty", a.rows_cap);
    HALO_CHECK(!device_qoff || a.q_offset == 0, ErrorCode::Kernel,
               "{}: with q_offset_word the q_offset is read on the device; q_offset must be 0, got {}", op, a.q_offset);
    HALO_CHECK(!device_qoff || a.rows_cap >= a.n_tokens, ErrorCode::Kernel,
               "{}: rows_cap {} is below n_tokens {}", op, a.rows_cap, a.n_tokens);
    HALO_CHECK(!device_qoff || a.tree_parent.empty(), ErrorCode::Unsupported,
               "{}: tree attention has no replayable form (q_offset_word must be empty)", op);
    const std::uint64_t rows_end =
        device_qoff ? std::uint64_t{a.rows_cap} : checked_add(std::uint64_t{a.q_offset}, a.n_tokens, op);
    (void)to_u32(rows_end, "attention history rows");
    const std::uint32_t items = to_u32(checked_mul(std::uint64_t{a.n_tokens}, a.n_head, op), "attention items");
    const std::uint64_t q_row = checked_add(checked_mul(std::uint64_t{a.n_head} - 1, qhs, op), a.head_dim, op) * k_f32;
    const Operand oq = operand(a.q, a.n_tokens, q_row, Access::Floats, align, op, "q");
    const Operand op_pool = pool_operand(a.kv_pool, a.n_pool_blocks, g.block_floats, align, info, op);
    const Operand ot = table_operand(a.block_table, rows_end, a.block_tokens, align, op);
    const Operand oo = operand(a.out, a.n_tokens, std::uint64_t{a.n_head} * a.head_dim * k_f32, Access::Floats, align,
                               op, "out");
    const Operand os = status_operand(a.status, align, op);
    require_disjoint(oo, "out", {{&oq, "q"}, {&op_pool, "kv_pool"}, {&ot, "block_table"}, {&os, "status"}}, op);
    require_disjoint(os, "status", {{&oq, "q"}, {&op_pool, "kv_pool"}, {&ot, "block_table"}}, op);
    // Without q_offset_word the table is bound again in the (unread) q_offset slot.
    const Operand oqw = device_qoff ? operand(a.q_offset_word, 1, 4, Access::Floats, align, op, "q_offset_word") : ot;
    // The status word is zeroed and atomically written in the same dispatch that reads the length.
    if (device_qoff) require_disjoint(oqw, "q_offset_word", {{&oo, "out"}, {&os, "status"}}, op);
    const std::uint32_t qoff_off = device_qoff ? oqw.off : 0u;
    if (!a.tree_parent.empty()) {
        // Tree attention (opt-in HALO_MTP_TREE): its own shader, fp32 pool only.
        HALO_CHECK(a.kv_type == KvType::F32, ErrorCode::Unsupported,
                   "{}: tree attention needs an fp32 KV pool (the fp16 / Q8 pools have no tree shader)", op);
        HALO_CHECK(a.n_tokens <= 32, ErrorCode::Unsupported, "{}: tree attention supports at most 32 rows, got {}", op,
                   a.n_tokens);
        const Operand opar = operand(a.tree_parent, 1, std::uint64_t{a.n_tokens} * 4, Access::Floats, align, op, "tree_parent");
        require_disjoint(oo, "out", {{&opar, "tree_parent"}}, op);
        struct TPush {
            std::uint32_t n_head, n_kv_head, head_dim, n_tokens, q_offset;
            float scale;
            std::uint32_t n_pool_blocks, block_floats, layer_off, bt, kv_dim, q_off, q_stride, q_head_stride, pool_off,
                tab_off, o_off, o_stride, st_off, par_off;
        } tpush{a.n_head,       a.n_kv_head,     a.head_dim,  a.n_tokens,      a.q_offset,
                a.scale,        a.n_pool_blocks, g.block_floats, g.layer_off,  a.block_tokens,
                static_cast<std::uint32_t>(kv_dim), oq.off,  oq.stride,       qhs,          op_pool.off,
                ot.off,         oo.off,          oo.stride,   os.off,          opar.off};
        const Kernel& tk = kernel("attention_tree", 6, sizeof(TPush), {{0, wg}}, {wg, 1, 1});
        const std::array tbindings{oq.binding, op_pool.binding, ot.binding, oo.binding, os.binding, opar.binding};
        const GroupCount tgroups = grid_1d(items, info.max_workgroup_count[0], info.max_workgroup_count[1]);
        zero_status(stream, a.status);
        stream.dispatch(tk, tbindings, tpush, tgroups, 0b11000);  // out + status written
        return;
    }
    if (a.kv_type != KvType::F32) {
        // Quantized pool (fp16 / Q8): its own shader; kv_dim is replaced by row_words in the push block.
        struct QPush {
            std::uint32_t n_head, n_kv_head, head_dim, n_tokens, q_offset;
            float scale;
            std::uint32_t n_pool_blocks, block_words, layer_off, bt, row_words, q_off, q_stride, q_head_stride, pool_off,
                tab_off, o_off, o_stride, st_off, qoff_off, rows_cap;
        } qpush{a.n_head,        a.n_kv_head,     a.head_dim,   a.n_tokens,   a.q_offset,  a.scale,
                a.n_pool_blocks, g.block_floats,  g.layer_off,  a.block_tokens, g.row_words, oq.off,
                oq.stride,       qhs,             op_pool.off,  ot.off,       oo.off,      oo.stride,
                os.off,          qoff_off,        a.rows_cap};
        const Kernel& qk = kernel(kv_shader("attention", a.kv_type), 6, sizeof(QPush), {{0, wg}}, {wg, 1, 1});
        const std::array qbindings{oq.binding, op_pool.binding, ot.binding, oo.binding, os.binding, oqw.binding};
        const GroupCount qgroups = grid_1d(items, info.max_workgroup_count[0], info.max_workgroup_count[1]);
        zero_status(stream, a.status);
        stream.dispatch(qk, qbindings, qpush, qgroups, 0b11000);  // out + status written
        return;
    }
    struct Push {
        std::uint32_t n_head, n_kv_head, head_dim, n_tokens, q_offset;
        float scale;
        std::uint32_t n_pool_blocks, block_floats, layer_off, bt, kv_dim, q_off, q_stride, q_head_stride, pool_off,
            tab_off, o_off, o_stride, st_off, qoff_off, rows_cap;
    } push{a.n_head,       a.n_kv_head,     a.head_dim,  a.n_tokens,      a.q_offset,
           a.scale,        a.n_pool_blocks, g.block_floats, g.layer_off,  a.block_tokens,
           static_cast<std::uint32_t>(kv_dim), oq.off,  oq.stride,       qhs,          op_pool.off,
           ot.off,         oo.off,          oo.stride,   os.off,          qoff_off,     a.rows_cap};
    const Kernel& k = kernel("attention", 6, sizeof(Push), {{0, wg}}, {wg, 1, 1});
    const std::array bindings{oq.binding, op_pool.binding, ot.binding, oo.binding, os.binding, oqw.binding};
    const GroupCount groups = grid_1d(items, info.max_workgroup_count[0], info.max_workgroup_count[1]);
    zero_status(stream, a.status);
    stream.dispatch(k, bindings, push, groups, 0b11000);  // out + status written
}

}  // namespace halo::vulkan

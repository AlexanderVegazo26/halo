// Operators only Qwen4 needs (DECISIONS D-018): hyper-connection mixing and the mixture of experts.
// Host side: validate every view (ops_internal.h), check aliasing, record one dispatch.
// Semantics: halo/backends/cpu/qwen4_ops.h.

#include <array>
#include <cmath>
#include <cstdint>
#include <string_view>

#include "halo/backends/vulkan/context.h"
#include "halo/backends/vulkan/ops.h"
#include "halo/core/error.h"
#include "ops_internal.h"
#include "vk_util.h"

namespace halo::vulkan {

using detail::Access;
using detail::checked_mul;
using detail::k_f32;
using detail::operand;
using detail::Operand;
using detail::require_disjoint;
using detail::to_u32;

namespace {

constexpr std::uint32_t k_row_wg = 256;
constexpr std::uint64_t k_route_bytes = 8;  // {expert u32, weight f32}

GroupCount grid(const DeviceInfo& info, std::uint64_t groups) {
    return grid_1d(groups, info.max_workgroup_count[0], info.max_workgroup_count[1]);
}

}  // namespace

void Ops::grouped_rms_norm(Stream& stream, const BufferView& x, const BufferView& w, const BufferView& y,
                           std::uint32_t rows, std::uint32_t groups, std::uint32_t cols, float eps) {
    constexpr std::string_view op = "grouped_rms_norm";
    HALO_CHECK(rows > 0 && groups > 0 && cols > 0, ErrorCode::Kernel, "{}: empty shape {}x{}x{}", op, rows, groups, cols);
    HALO_CHECK(eps >= 0.0f, ErrorCode::Kernel, "{}: negative eps", op);
    const DeviceInfo& info = ctx_->info();
    const std::uint64_t align = info.min_storage_buffer_offset_alignment;
    const std::uint64_t row = checked_mul(std::uint64_t{groups} * cols, k_f32, op);
    const Operand ox = operand(x, rows, row, Access::Floats, align, op, "x");
    const Operand ow = operand(w, 1, row, Access::Floats, align, op, "w");
    const Operand oy = operand(y, rows, row, Access::Floats, align, op, "y");
    require_disjoint(oy, "y", {{&ox, "x"}, {&ow, "w"}}, op);
    const std::uint32_t wg = options_.reduce_workgroup;
    struct Push {
        std::uint32_t rows, cols;
        float eps;
        std::uint32_t x_off, x_stride, w_off, y_off, y_stride, groups;
    } push{rows, cols, eps, ox.off, ox.stride, ow.off, oy.off, oy.stride, groups};
    const Kernel& k = kernel("grouped_rms_norm", 3, sizeof(Push), {{0, wg}}, {wg, 1, 1});
    const std::array bindings{ox.binding, ow.binding, oy.binding};
    stream.dispatch(k, bindings, push, grid(info, std::uint64_t{rows} * groups), 0b100);
}

void Ops::hc_mix(Stream& stream, const BufferView& xn, const BufferView& gate, const BufferView& out, std::uint32_t rows,
                 std::uint32_t streams, std::uint32_t cols) {
    constexpr std::string_view op = "hc_mix";
    HALO_CHECK(rows > 0 && streams > 0 && cols > 0, ErrorCode::Kernel, "{}: empty shape {}x{}x{}", op, rows, streams, cols);
    const DeviceInfo& info = ctx_->info();
    const std::uint64_t align = info.min_storage_buffer_offset_alignment;
    const std::uint64_t wide = checked_mul(std::uint64_t{streams} * cols, k_f32, op);
    const Operand ox = operand(xn, rows, wide, Access::Floats, align, op, "xn");
    const Operand og = operand(gate, rows, wide, Access::Floats, align, op, "gate");
    const Operand oo = operand(out, rows, std::uint64_t{cols} * k_f32, Access::Floats, align, op, "out");
    require_disjoint(oo, "out", {{&ox, "xn"}, {&og, "gate"}}, op);
    struct Push {
        std::uint32_t rows, cols, streams, x_off, x_stride, g_off, g_stride, o_off, o_stride;
    } push{rows, cols, streams, ox.off, ox.stride, og.off, og.stride, oo.off, oo.stride};
    const Kernel& k = kernel("hc_mix", 3, sizeof(Push), {{0, k_row_wg}}, {k_row_wg, 1, 1});
    const std::array bindings{ox.binding, og.binding, oo.binding};
    stream.dispatch(k, bindings, push, grid(info, rows), 0b100);
}

void Ops::hc_combine(Stream& stream, const BufferView& res, const BufferView& block, const BufferView& inject,
                     std::uint32_t rows, std::uint32_t streams, std::uint32_t cols) {
    constexpr std::string_view op = "hc_combine";
    HALO_CHECK(rows > 0 && streams > 0 && cols > 0, ErrorCode::Kernel, "{}: empty shape {}x{}x{}", op, rows, streams, cols);
    const DeviceInfo& info = ctx_->info();
    const std::uint64_t align = info.min_storage_buffer_offset_alignment;
    const std::uint64_t wide = checked_mul(std::uint64_t{streams} * cols, k_f32, op);
    const Operand orr = operand(res, rows, wide, Access::Floats, align, op, "res");
    const Operand ob = operand(block, rows, std::uint64_t{cols} * k_f32, Access::Floats, align, op, "block");
    const Operand oj = operand(inject, rows, std::uint64_t{streams} * k_f32, Access::Floats, align, op, "inject");
    require_disjoint(orr, "res", {{&ob, "block"}, {&oj, "inject"}}, op);
    struct Push {
        std::uint32_t rows, cols, streams, r_off, r_stride, b_off, b_stride, j_off, j_stride;
    } push{rows, cols, streams, orr.off, orr.stride, ob.off, ob.stride, oj.off, oj.stride};
    const Kernel& k = kernel("hc_combine", 3, sizeof(Push), {{0, k_row_wg}}, {k_row_wg, 1, 1});
    const std::array bindings{orr.binding, ob.binding, oj.binding};
    stream.dispatch(k, bindings, push, grid(info, std::uint64_t{rows} * streams), 0b001);
}

void Ops::moe_route(Stream& stream, const BufferView& logits, const BufferView& routes, std::uint32_t rows,
                    std::uint32_t n_expert, std::uint32_t k, float scale) {
    constexpr std::string_view op = "moe_route";
    const std::uint32_t wg = options_.reduce_workgroup;
    HALO_CHECK(rows > 0 && k > 0 && k <= n_expert, ErrorCode::Kernel, "{}: rows={} k={} n_expert={}", op, rows, k, n_expert);
    HALO_CHECK(n_expert <= wg, ErrorCode::Unsupported, "{}: {} experts exceed the workgroup size {}", op, n_expert, wg);
    HALO_CHECK(std::isfinite(scale), ErrorCode::Kernel, "{}: scale is not finite", op);
    const DeviceInfo& info = ctx_->info();
    const std::uint64_t align = info.min_storage_buffer_offset_alignment;
    const Operand ol = operand(logits, rows, std::uint64_t{n_expert} * k_f32, Access::Floats, align, op, "logits");
    const Operand orr = operand(routes, 1, checked_mul(std::uint64_t{rows} * k, k_route_bytes, op), Access::Floats, align,
                                op, "routes");
    require_disjoint(orr, "routes", {{&ol, "logits"}}, op);
    struct Push {
        std::uint32_t rows, n, k;
        float scale;
        std::uint32_t l_off, l_stride, r_off;
    } push{rows, n_expert, k, scale, ol.off, ol.stride, orr.off};
    const Kernel& kn = kernel("moe_route", 2, sizeof(Push), {{0, wg}}, {wg, 1, 1});
    const std::array bindings{ol.binding, orr.binding};
    stream.dispatch(kn, bindings, push, grid(info, rows), 0b10);
}

void Ops::gemv_experts(Stream& stream, const ExpertGemvArgs& a) {
    constexpr std::string_view op = "gemv_experts";
    HALO_CHECK(a.n_expert > 0 && a.rows > 0 && a.cols > 0 && a.n_tokens > 0 && a.k > 0, ErrorCode::Kernel,
               "{}: empty shape ({} experts of {}x{}, {} tokens, k={})", op, a.n_expert, a.rows, a.cols, a.n_tokens, a.k);
    HALO_CHECK(a.wtype == DType::Q4_K || a.wtype == DType::Q5_K || a.wtype == DType::Q6_K, ErrorCode::Unsupported,
               "{}: weight type id {} is not supported (Q4_K, Q5_K, Q6_K)", op, static_cast<std::uint32_t>(a.wtype));
    const DeviceInfo& info = ctx_->info();
    const std::uint64_t align = info.min_storage_buffer_offset_alignment;
    const std::uint64_t slots = std::uint64_t{a.n_tokens} * a.k;
    const std::uint64_t groups = checked_mul(slots, a.rows, op);
    const Operand ow = operand(a.w, checked_mul(a.n_expert, a.rows, op), matvec_row_bytes(a.wtype, a.cols), Access::Words,
                               align, op, "W");
    HALO_CHECK(ow.binding.range <= detail::binding_limit(options_, info), ErrorCode::Unsupported,
               "{}: W ({} bytes) does not fit in one binding", op, ow.binding.range);
    const Operand ox = operand(a.x, a.x_per_expert ? slots : a.n_tokens, std::uint64_t{a.cols} * k_f32, Access::Floats,
                               align, op, "x");
    const Operand orr = operand(a.routes, 1, checked_mul(slots, k_route_bytes, op), Access::Floats, align, op, "routes");
    const Operand oy = operand(a.y, slots, std::uint64_t{a.rows} * k_f32, Access::Floats, align, op, "y");
    require_disjoint(oy, "y", {{&ow, "W"}, {&ox, "x"}, {&orr, "routes"}}, op);
    // = matvec_push_core.glsl + the HALO_EXPERTS tail of matvec_io.glsl.
    struct Push {
        std::uint32_t rows, cols, n_vec, w_off, w_stride, x_off, x_stride, y_off, y_stride;
        std::uint32_t ex_rows, ex_n, ex_x_div, ex_off;
    } push{to_u32(groups, "gemv_experts workgroups"),
           a.cols, 1, ow.off, ow.stride, ox.off, ox.stride, oy.off, oy.stride,
           a.rows, a.n_expert, a.x_per_expert ? 1u : a.k, orr.off};
    // The workgroup size of the plain SWAR matvecs (Ops::gemv_impl), so the reduction tree is the same one.
    const std::uint32_t wg = options_.gemv_workgroup != 0 ? options_.gemv_workgroup : 64;
    const Kernel& k = kernel(detail::weight_shader("matvec", a.wtype) + "_experts", 4, sizeof(Push), {{0, wg}, {1, 0}},
                             {wg, 1, 1});
    const std::array bindings{ow.binding, ox.binding, oy.binding, orr.binding};
    stream.dispatch(k, bindings, push, grid(info, groups), 0b0100);
}

void Ops::moe_combine(Stream& stream, const BufferView& routes, const BufferView& y, const BufferView& shared,
                      const BufferView& shared_gate, const BufferView& out, std::uint32_t rows, std::uint32_t k,
                      std::uint32_t cols) {
    constexpr std::string_view op = "moe_combine";
    HALO_CHECK(rows > 0 && k > 0 && cols > 0, ErrorCode::Kernel, "{}: empty shape {}x{}x{}", op, rows, k, cols);
    const DeviceInfo& info = ctx_->info();
    const std::uint64_t align = info.min_storage_buffer_offset_alignment;
    const std::uint64_t slots = std::uint64_t{rows} * k;
    const std::uint64_t row = std::uint64_t{cols} * k_f32;
    const Operand orr = operand(routes, 1, checked_mul(slots, k_route_bytes, op), Access::Floats, align, op, "routes");
    const Operand oy = operand(y, slots, row, Access::Floats, align, op, "y");
    const Operand os = operand(shared, rows, row, Access::Floats, align, op, "shared");
    const Operand og = operand(shared_gate, rows, k_f32, Access::Floats, align, op, "shared_gate");
    const Operand oo = operand(out, rows, row, Access::Floats, align, op, "out");
    require_disjoint(oo, "out", {{&orr, "routes"}, {&oy, "y"}, {&os, "shared"}, {&og, "shared_gate"}}, op);
    struct Push {
        std::uint32_t rows, cols, k, r_off, y_off, y_stride, s_off, s_stride, g_off, g_stride, o_off, o_stride;
    } push{rows, cols, k, orr.off, oy.off, oy.stride, os.off, os.stride, og.off, og.stride, oo.off, oo.stride};
    const Kernel& kn = kernel("moe_combine", 5, sizeof(Push), {{0, k_row_wg}}, {k_row_wg, 1, 1});
    const std::array bindings{orr.binding, oy.binding, os.binding, og.binding, oo.binding};
    stream.dispatch(kn, bindings, push, grid(info, rows), 0b10000);
}

}  // namespace halo::vulkan

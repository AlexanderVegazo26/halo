// HALO_EXPERTS build of the SWAR matvecs (matvec_<type>_experts: matmul/matvec_<type>.comp built with
// -DHALO_EXPERTS): the mixture-of-experts gemv of Ops::gemv_experts. W stacks n_expert matrices of ex_rows rows.
// Slot s = t * k + j is the j-th expert of token t, chosen on the device by qwen4/moe_route.comp:
//   y[s][r] = sum_c W[route[s].expert * ex_rows + r, c] * x[s / x_div][c]
// One workgroup per (slot, r); pc.rows = slots * ex_rows and pc.n_vec = 1. The row body is the plain decode form,
// so y[s] is bit for bit the plain gemv over that expert's matrix. Included at the end of matvec_io.glsl.
#ifndef HALO_MATVEC_EXPERTS_GLSL
#define HALO_MATVEC_EXPERTS_GLSL

#if defined(HALO_FUSE_NORM) || defined(HALO_SWIGLU) || defined(HALO_SUBGROUP_REDUCE)
#error HALO_EXPERTS is a variant of its own, never combined with another one
#endif

layout(std430, binding = 3) readonly buffer Route { uint route[]; };  // {expert, weight (f32 bits)} per slot

// Set once per workgroup by halo_expert_setup().
uint g_ex_w_row = 0u;
uint g_ex_x = 0u;
uint g_ex_y = 0u;

void halo_expert_setup(const uint group) {
    const uint slot = group / pc.ex_rows;
    const uint r = group - slot * pc.ex_rows;
    // moe_route only writes experts below n_expert; the clamp keeps a corrupt route inside W.
    const uint e = min(route[pc.ex_off + 2u * slot], pc.ex_n - 1u);
    g_ex_w_row = e * pc.ex_rows + r;
    g_ex_x = (slot / pc.ex_x_div) * pc.x_stride;
    g_ex_y = pc.y_off + slot * pc.y_stride + r;
}

#define HALO_ROW_OFF(row) (pc.w_off + g_ex_w_row * pc.w_stride)
#define HALO_X(i) x[g_ex_x + (i)]
#define HALO_SET_VEC(t)
#define HALO_TREE_STORE(t, row, v) y[g_ex_y] = (v)

#endif  // HALO_MATVEC_EXPERTS_GLSL

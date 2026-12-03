// SwiGLU epilogue of the tree-built gemv (matvec_<type>_swiglu: matvec_<type>.comp built with
// -DHALO_SWIGLU; next.md step 6). qwen35's fused gate|up gemv (HALO_FUSE_GEMV=ffn) runs over W =
// [gate rows; up rows] (2 * pc.rows rows, gate rows first) and stores, instead of the two halves,
//   y[t][r] = silu(gate[t][r]) * up[t][r]   for r < pc.rows (= n_ff), t < n_vec
// with exactly eltwise/eltwise.comp's SWIGLU expression, so the result is bit for bit the plain gemv
// followed by swiglu on its two row halves (VkHead.GemvSwiglu*), and the [R, 2 n_ff] intermediate and
// the swiglu dispatch disappear.
//
// One workgroup per OUTPUT row r: it runs the type's own row body (halo_mv_row, defined by the .comp
// or common/matvec_quant_main.glsl after this file) for W row r and then W row r + pc.rows. Each body
// ends in tree_finish1() / tree_finish() (common/matvec_tree_reduce.glsl, which includes this file
// under HALO_SWIGLU), whose HALO_TREE_STORE keeps the row sum of every vector in swg[] instead of
// writing y; the sums themselves are computed exactly as in the plain build. Thread t < n_vec then
// writes vector t's output.
//
// Expects from the includer (before matvec_tree_reduce.glsl): WG, MAX_VEC, pc (rows, n_vec, y_off,
// y_stride) and the y buffer.
#ifndef HALO_MATVEC_SWIGLU_GLSL
#define HALO_MATVEC_SWIGLU_GLSL

#include "halo_math.glsl"  // halo_silu()

shared float swg[2u * MAX_VEC];  // vector t: swg[2t] = gate row sum, swg[2t + 1] = up row sum
uint swg_half = 0u;              // 0 while the gate row runs, 1 while the up row runs

#define HALO_TREE_STORE(t, row, v) swg[2u * (t) + swg_half] = (v)

void halo_mv_row(const uint row);  // the type's row body (one W row, every vector of the chunk)

void halo_swiglu_rows(const uint row) {
    swg_half = 0u;
    halo_mv_row(row);  // gate
    swg_half = 1u;
    halo_mv_row(row + pc.rows);  // up
    barrier();  // thread 0 stored both sums of every vector
    const uint t = gl_LocalInvocationID.x;
    if (t < pc.n_vec) {
        const float g = swg[2u * t];
        const float u = swg[2u * t + 1u];
        precise float r = halo_silu(g) * u;  // = eltwise.comp OP 1 (SWIGLU)
        y[pc.y_off + t * pc.y_stride + row] = r;
    }
}

#endif  // HALO_MATVEC_SWIGLU_GLSL

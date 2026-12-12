// HALO_FUSE_NORM prologue of the matvec_<type>_normed shaders (matvec_<type>.comp + -DHALO_FUSE_NORM)
// (y = W * (rms_norm(x) * nw), any n_vec up to MAX_VEC per dispatch). Include it after the shader's bindings
// and push block (common/matvec_io.glsl), MAX_VEC and BATCHED, and before the per-type main: it needs `xr` (raw input),
// `nw` (norm weight), `WG`, `MAX_VEC` and `pc.{cols, n_vec, x_stride, xr_off, nw_off, eps}`, and it defines
// HALO_X and HALO_SET_VEC for the main.
//
// Batched form (MTP verify, n_vec > 1): vector t's raw row starts at element t * x_stride of xr. The prologue
// computes every vector's inv_rms by the same tree as rms_norm.comp's row t, and the main calls HALO_SET_VEC(t)
// before it reads vector t (index t * x_stride + c), so HALO_X scales by that vector's inv_rms and reads norm
// weight c. Each row of the batch is then bit for bit rms_norm over the batch + the batched gemv (VkHead).
//
// The row RMS is computed once per workgroup by norm_prologue(), and the included main reads the
// normalized input x[c] = (xr[c] * inv_rms) * nw[c] through HALO_X(c), computed as it is read. A workgroup
// covers one row and reads each input element once, so staging the normalized row in shared memory
// (cols x 4 bytes: 20 KiB at the 27B's 5120) bought no reuse, capped cols by the shared-memory size and cut
// how many workgroups fit on a CU. The host sends x_off = 0, so the main's indices are element indices c.
#ifndef HALO_MATVEC_NORMED_GLSL
#define HALO_MATVEC_NORMED_GLSL

#include "rms_norm_tree.glsl"

const uint HALO_NORM_LANES = 256u;  // = rms_norm.comp's default WG (the host fuses only at 256)
shared float rn[HALO_NORM_LANES];
float g_inv_rms[MAX_VEC];  // set by norm_prologue() before the main runs; the same values in every invocation
uint g_vec = 0u;           // the vector HALO_X reads (HALO_SET_VEC; the decode form never moves it off 0)
// The decode pipeline (BATCHED == 0, n_vec == 1) folds this to vector 0: a scalar inv_rms, no array index.
uint normed_vec() { return BATCHED == 0u ? 0u : g_vec; }
float normed_x(const uint i) {
    const uint v = normed_vec();
    return halo_rms_scale(xr[pc.xr_off + i], g_inv_rms[v], nw[pc.nw_off + i - v * pc.x_stride]);
}
#define HALO_X(i) normed_x(i)
#define HALO_SET_VEC(t) g_vec = (t)

// The same steps as rms_norm.comp with its default WG = 256, taken from common/rms_norm_tree.glsl:
// 256 virtual lanes (lane l sums elements l, l+256, ...) folded by the same fixed tree, so inv_rms is
// bitwise equal to the separate norm's when the host's reduce_workgroup is 256, and halo_rms_scale is
// the same x*inv then *w. One tree per vector of the dispatch; the barrier after reading rn[0] keeps the
// next vector's lane sums from overwriting it early (n_vec is uniform, so every invocation takes it).
void norm_prologue() {
    const uint tid = gl_LocalInvocationID.x;
    const uint nv = BATCHED == 0u ? 1u : pc.n_vec;  // the decode pipeline runs exactly one tree
    for (uint t = 0u; t < MAX_VEC; ++t) {
        if (t >= nv) break;
        const uint base = pc.xr_off + t * pc.x_stride;
        for (uint l = tid; l < HALO_NORM_LANES; l += WG)
            HALO_RMS_LANE_SUM(rn, l, HALO_NORM_LANES, pc.cols, i, xr[base + i])
        HALO_RMS_TREE_REDUCE(rn, HALO_NORM_LANES, tid, WG)
        g_inv_rms[t] = halo_rms_inv(rn[0], pc.cols, pc.eps);
        barrier();
    }
}

#endif  // HALO_MATVEC_NORMED_GLSL

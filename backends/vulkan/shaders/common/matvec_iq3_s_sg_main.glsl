// HALO_SUBGROUP_REDUCE body of matvec_iq3_s (every n_vec, 1..NV): see matvec_q5_k_sg_main.glsl. Same
// thread mapping, dequant and apply as the tree entry in matvec_iq3_s_main.glsl, then sg_finish().
// main() has already staged the grid (halo_iq3s_setup, ends with a barrier).
#define IQ3S_PASTE2(a, b) a##b
#define IQ3S_PASTE(a, b) IQ3S_PASTE2(a, b)

void IQ3S_PASTE(iq3s_sg_, IQ3S_FN)(const uint row, const uint row_off) {
    const uint tid = gl_LocalInvocationID.x;
    const uint ib32 = tid & 7u;   // 8 threads per block, one 32-element group each
    const uint nblocks = pc.cols >> 8;

    for (uint t = 0u; t < NV; ++t) g_acc[t] = 0.0;
    for (uint blk = tid >> 3; blk < nblocks; blk += WG / 8u) {
        const QI3SBlock b = IQ3S_PASTE(iq3s_dequant_, IQ3S_FN)(row_off + blk * 110u, ib32);
        const uint xb = pc.x_off + blk * 256u + 32u * ib32;
        for (uint t = 0u; t < NV; ++t)
            g_acc[t] = IQ3S_PASTE(iq3s_apply_, IQ3S_FN)(b, xb + t * pc.x_stride, g_acc[t]);
    }
    sg_finish(tid, row);
}

#undef IQ3S_PASTE
#undef IQ3S_PASTE2

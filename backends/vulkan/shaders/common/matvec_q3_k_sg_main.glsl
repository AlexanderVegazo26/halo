// HALO_SUBGROUP_REDUCE body of matvec_q3_k (every n_vec, 1..NV): see matvec_q5_k_sg_main.glsl. Same
// thread mapping, dequant and apply as the tree entry in matvec_q3_k_main.glsl, then sg_finish().
#define Q3K_PASTE2(a, b) a##b
#define Q3K_PASTE(a, b) Q3K_PASTE2(a, b)

void Q3K_PASTE(q3k_sg_, Q3K_FN)(const uint row, const uint row_off) {
    const uint tid = gl_LocalInvocationID.x;
    const uint itid = tid & 15u;
    const uint v_im = itid >> 3;   // 0: elements 0.., 1: 128..
    const uint v_in = itid & 7u;
    const uint l0 = 2u * v_in;
    const uint q_off = 32u * v_im + l0;
    const uint y_off = 128u * v_im + l0;
    const uint nblocks = pc.cols >> 8;

    for (uint t = 0u; t < NV; ++t) g_acc[t] = 0.0;
    for (uint blk = tid >> 4; blk < nblocks; blk += WG / 16u) {
        const Q3KBlock b = Q3K_PASTE(q3k_dequant_, Q3K_FN)(row_off + blk * 110u, v_im, v_in, q_off);
        const uint xb = pc.x_off + blk * 256u + y_off;
        for (uint t = 0u; t < NV; ++t)
            g_acc[t] = Q3K_PASTE(q3k_apply_, Q3K_FN)(b, xb + t * pc.x_stride, g_acc[t]);
    }
    sg_finish(tid, row);
}

#undef Q3K_PASTE
#undef Q3K_PASTE2

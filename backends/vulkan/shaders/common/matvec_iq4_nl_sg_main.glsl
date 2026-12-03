// HALO_SUBGROUP_REDUCE body of matvec_iq4_nl (every n_vec, 1..NV): see matvec_q5_k_sg_main.glsl. Same
// thread mapping, dequant and apply as the tree entry in matvec_iq4_nl_main.glsl, then sg_finish().
#define IQ4NL_PASTE2(a, b) a##b
#define IQ4NL_PASTE(a, b) IQ4NL_PASTE2(a, b)

void IQ4NL_PASTE(iq4nl_sg_, IQ4NL_FN)(const uint row, const uint row_off) {
    const uint tid = gl_LocalInvocationID.x;
    const uint ib32 = tid & 7u;   // 8 threads per 256-value superblock, one block each
    const uint nblocks = pc.cols >> 5;  // 32-value blocks

    for (uint t = 0u; t < NV; ++t) g_acc[t] = 0.0;
    for (uint g = tid >> 3; g * 8u < nblocks; g += WG / 8u) {
        const uint gb = g * 8u + ib32;
        if (gb < nblocks) {
            const QI4NLBlock b = IQ4NL_PASTE(iq4nl_dequant_, IQ4NL_FN)(row_off + gb * 18u);
            const uint xb = pc.x_off + gb * 32u;
            for (uint t = 0u; t < NV; ++t)
                g_acc[t] = IQ4NL_PASTE(iq4nl_apply_, IQ4NL_FN)(b, xb + t * pc.x_stride, g_acc[t]);
        }
    }
    sg_finish(tid, row);
}

#undef IQ4NL_PASTE
#undef IQ4NL_PASTE2

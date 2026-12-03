// Element dequantization of ggml IQ4_NL. block_iq4_nl (ggml-common.h, MIT): { fp16 d;
// uint8 qs[16]; } = 18 bytes / 32 values; value j = d * kvalues_iq4nl[nibble] (low nibbles of
// qs for j < 16, high nibbles for j >= 16) — tensor::dequantize_row's expression, uncontracted.
// Include after HALO_DEFINE_BYTE_READERS(<weight buffer>). Shared by matvec_iq4_nl, get_rows_iq4_nl and
// matmul_cm_iq4_nl.
#ifndef HALO_DEQUANT_GLSL
#define HALO_DEQUANT_GLSL

#define HALO_DQ_QK 32
const uint DQ_QK = 32u;
const uint DQ_BLOCK_BYTES = 18u;

// ggml kvalues_iq4nl (ggml-common.h, MIT)
const int KVALUES[16] = int[16](-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113);

// HALO_DQ_KV_SHARED (the matmul_cm GEMM, which calls halo_dequant per staged element): a const
// array indexed dynamically lowers to scratch memory on ACO (see dequant_iq3_s.glsl), so stage the
// 16 values in workgroup-shared memory once (HALO_DEQUANT_SETUP, run by the main before any
// halo_dequant call). Same ints, so the same floats. Other includers keep the const lookup.
#ifdef HALO_DQ_KV_SHARED
shared int dq_kv_sh[16];
void halo_dq_kv_setup() {
    for (uint i = gl_LocalInvocationID.x; i < 16u; i += gl_WorkGroupSize.x) dq_kv_sh[i] = KVALUES[i];
    barrier();
}
#define HALO_DEQUANT_SETUP halo_dq_kv_setup()
#define HALO_DQ_KV(n) dq_kv_sh[n]
#else
#define HALO_DQ_KV(n) KVALUES[n]
#endif

float halo_dequant(uint row_off, uint c) {
    const uint bo = row_off + (c / DQ_QK) * DQ_BLOCK_BYTES;
    const uint j = c % DQ_QK;
    const float d = read_f16(bo);
    const uint qb = read_u8(bo + 2u + (j % 16u));
    const uint nib = j < 16u ? (qb & 0xFu) : (qb >> 4);
    precise float r = d * float(HALO_DQ_KV(nib));
    return r;
}

#endif

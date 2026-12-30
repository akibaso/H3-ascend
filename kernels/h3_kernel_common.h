#pragma once
#include "kernel_operator.h"

namespace h3_dev {
using namespace AscendC;

// Newton-Raphson refined reciprocal: 1/x to full FP32 24-bit precision.
__aicore__ inline void recip_refined(
    LocalTensor<float> dst, LocalTensor<float> x,
    LocalTensor<float> tmp, uint32_t n) {
    Reciprocal(dst, x, n);
    PipeBarrier<PIPE_V>();
    Mul(tmp, x, dst, n);
    PipeBarrier<PIPE_V>();
    Muls(tmp, tmp, -1.0f, n);
    PipeBarrier<PIPE_V>();
    Adds(tmp, tmp, 2.0f, n);
    PipeBarrier<PIPE_V>();
    Mul(dst, dst, tmp, n);
    PipeBarrier<PIPE_V>();
}

// Newton-Raphson refined rsqrt: 1/sqrt(x) to full FP32 24-bit precision.
__aicore__ inline void rsqrt_refined(
    LocalTensor<float> dst, LocalTensor<float> x,
    LocalTensor<float> tmp, uint32_t n) {
    Rsqrt(dst, x, n);
    PipeBarrier<PIPE_V>();
    Mul(tmp, dst, dst, n);
    PipeBarrier<PIPE_V>();
    Mul(tmp, tmp, x, n);
    PipeBarrier<PIPE_V>();
    Muls(tmp, tmp, -0.5f, n);
    PipeBarrier<PIPE_V>();
    Adds(tmp, tmp, 1.5f, n);
    PipeBarrier<PIPE_V>();
    Mul(dst, dst, tmp, n);
    PipeBarrier<PIPE_V>();
}

// Scalar rsqrt using 8-lane vector rsqrt_refined.
__aicore__ inline float rsqrt_scalar_f32(
    float val, LocalTensor<float> v8, LocalTensor<float> r8, LocalTensor<float> t8) {
    for (uint32_t i = 0; i < 8; ++i) v8.SetValue(i, 1.0f);
    v8.SetValue(0, val);
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    rsqrt_refined(r8, v8, t8, 8);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    return r8.GetValue(0);
}

// Scalar exp using 8-lane vector Exp.
__aicore__ inline float exp_scalar_f32(
    float val, LocalTensor<float> v8, LocalTensor<float> r8) {
    for (uint32_t i = 0; i < 8; ++i) v8.SetValue(i, 0.0f);
    v8.SetValue(0, val);
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    Exp(r8, v8, 8);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    return r8.GetValue(0);
}

// Exact FP32 sum over n elements (n % 64 == 0, n <= 16384).
__aicore__ inline float reduce_sum_f32(
    LocalTensor<float> x, LocalTensor<float> redA, uint32_t n) {
    uint32_t m = n / 64;
    WholeReduceSum<float>(redA, x, 64, m, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    float s = 0.0f;
    for (uint32_t i = 0; i < m; ++i) {
        s += redA.GetValue(i);
    }
    return s;
}

// Reduce max over 256 FP32 elements in acc[256] (clobbers acc).
__aicore__ inline float reduce_max_256_f32(LocalTensor<float> acc) {
    Max(acc, acc, acc[128], 128);
    PipeBarrier<PIPE_V>();
    Max(acc, acc, acc[64], 64);
    PipeBarrier<PIPE_V>();
    Max(acc, acc, acc[32], 32);
    PipeBarrier<PIPE_V>();
    Max(acc, acc, acc[16], 16);
    PipeBarrier<PIPE_V>();
    Max(acc, acc, acc[8], 8);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    float mx = acc.GetValue(0);
    for (uint32_t i = 1; i < 8; ++i) {
        float v = acc.GetValue(i);
        if (v > mx) mx = v;
    }
    return mx;
}

// Precompute 16x16 FP32 transpose byte offsets for Gather(vt, v, tIdx, 0, 256).
__aicore__ inline void init_transpose16_idx(LocalTensor<uint32_t> tIdx) {
    for (uint32_t r = 0; r < 16; ++r) {
        for (uint32_t c = 0; c < 16; ++c) {
            tIdx.SetValue(r * 16 + c, (c * 16 + r) * 4U);
        }
    }
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
}

// Column-wise H16 = H4 \otimes H4 on a 16x16 FP32 matrix stored row-major in buf[256].
// Regular Hadamard H4 = [[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]].
__aicore__ inline void h16_col_pass(
    LocalTensor<float> buf,
    LocalTensor<float> p0, LocalTensor<float> m0,
    LocalTensor<float> p1, LocalTensor<float> m1) {
    // Stage s = 64 (4 blocks of 64 floats)
    Add(p0, buf[0],   buf[64],  64);
    Sub(m0, buf[0],   buf[64],  64);
    Add(p1, buf[128], buf[192], 64);
    Sub(m1, buf[128], buf[192], 64);
    PipeBarrier<PIPE_V>();
    Add(buf[0],   p0, m1, 64);
    Sub(buf[64],  p0, m1, 64);
    Add(buf[128], m0, p1, 64);
    Sub(buf[192], p1, m0, 64);
    PipeBarrier<PIPE_V>();

    // Stage s = 16 (4 groups x 4 blocks of 16 floats)
    for (uint32_t g = 0; g < 4; ++g) {
        uint32_t o = g * 64;
        Add(p0, buf[o],      buf[o + 16], 16);
        Sub(m0, buf[o],      buf[o + 16], 16);
        Add(p1, buf[o + 32], buf[o + 48], 16);
        Sub(m1, buf[o + 32], buf[o + 48], 16);
        PipeBarrier<PIPE_V>();
        Add(buf[o],      p0, m1, 16);
        Sub(buf[o + 16], p0, m1, 16);
        Add(buf[o + 32], m0, p1, 16);
        Sub(buf[o + 48], p1, m0, 16);
        PipeBarrier<PIPE_V>();
    }
}

// Exact in-place 256-dim Regular Hadamard H256 = (H4^{\otimes 4}) / 16 in FP32.
__aicore__ inline void fwht256_h4_inplace(
    LocalTensor<float> v,
    LocalTensor<float> vt,
    LocalTensor<float> p0, LocalTensor<float> m0,
    LocalTensor<float> p1, LocalTensor<float> m1,
    LocalTensor<uint32_t> tIdx) {
    h16_col_pass(v, p0, m0, p1, m1);
    Gather(vt, v, tIdx, 0, 256);
    PipeBarrier<PIPE_V>();
    h16_col_pass(vt, p0, m0, p1, m1);
    Gather(v, vt, tIdx, 0, 256);
    PipeBarrier<PIPE_V>();
    Muls(v, v, 0.0625f, 256);
    PipeBarrier<PIPE_V>();
}

// Exact dav_m200 FP32 -> INT8 with round-to-nearest-even and [-128, 127] clamp on 256 elems.
__aicore__ inline void f32_to_i8_rint_clamp_256(
    LocalTensor<int8_t> dstI8,
    LocalTensor<float> srcF,
    float inv_scale,
    LocalTensor<float> tmpF,
    LocalTensor<int32_t> tmpI32,
    LocalTensor<half> tmpH) {
    Muls(tmpF, srcF, inv_scale, 256);
    PipeBarrier<PIPE_V>();
    Maxs(tmpF, tmpF, -128.0f, 256);
    PipeBarrier<PIPE_V>();
    Mins(tmpF, tmpF, 127.0f, 256);
    PipeBarrier<PIPE_V>();
    Cast(tmpI32, tmpF, RoundMode::CAST_RINT, 256);
    PipeBarrier<PIPE_V>();
    Cast(tmpF, tmpI32, RoundMode::CAST_NONE, 256);
    PipeBarrier<PIPE_V>();
    Cast(tmpH, tmpF, RoundMode::CAST_NONE, 256);
    PipeBarrier<PIPE_V>();
    Cast(dstI8, tmpH, RoundMode::CAST_ROUND, 256);
    PipeBarrier<PIPE_V>();
}

} // namespace h3_dev

#include "h3_m2_common.h"

#include <aclnnop/aclnn_add.h>
#include <aclnnop/aclnn_addcmul.h>
#include <aclnnop/aclnn_cast.h>
#include <aclnnop/aclnn_convolution.h>
#include <aclnnop/aclnn_gelu.h>
#include <aclnnop/aclnn_gelu_v2.h>
#include <aclnnop/aclnn_layer_norm.h>
#include <aclnnop/aclnn_mm.h>
#include <aclnnop/aclnn_mul.h>
#include <aclnnop/aclnn_permute.h>
#include <aclnnop/aclnn_prompt_flash_attention_v3.h>
#include <aclnnop/aclnn_rms_norm.h>
#include <aclnnop/aclnn_silu.h>

namespace h3m2 {

void conv_nd(h3::DieContext& dc,
             const void* x, aclDataType xdt, const std::vector<int64_t>& xshape,
             const void* w, aclDataType wdt, const std::vector<int64_t>& wshape,
             const void* bias, aclDataType bias_dt,
             const std::vector<int64_t>& stride, const std::vector<int64_t>& pad,
             const std::vector<int64_t>& dil, bool transposed,
             const std::vector<int64_t>& out_pad,
             void* out, aclDataType out_dt, const std::vector<int64_t>& oshape) {
    std::lock_guard<std::mutex> lk(h3::g_opapi_mutex());
    aclFormat fmt = ACL_FORMAT_ND;
    if (xshape.size() == 3) fmt = ACL_FORMAT_NCL;
    else if (xshape.size() == 4) fmt = ACL_FORMAT_NCHW;
    else if (xshape.size() == 5) fmt = ACL_FORMAT_NCDHW;
    TensorRAII xt(nd(const_cast<void*>(x), xdt, xshape, fmt));
    TensorRAII wt(nd(const_cast<void*>(w), wdt, wshape, fmt));
    TensorRAII bt(bias ? nd(const_cast<void*>(bias), bias_dt, {transposed ? wshape[1] : wshape[0]}) : nullptr);
    TensorRAII ot(nd(out, out_dt, oshape, fmt));
    IntArray st_arr(stride), pd_arr(pad), dl_arr(dil);
    std::vector<int64_t> opv = out_pad.empty() ? std::vector<int64_t>(stride.size(), 0) : out_pad;
    IntArray op_arr(opv);
    // cubeMathType=1 (KEEP_DTYPE) keeps FP32 conv in FP32 and FP16 conv in FP16
    int8_t cube_math = 1; // ALLOW_FP32_DOWN_PRECISION (required on Ascend 310P3)
    run_op_locked(dc, "aclnnConvolution",
        [&](uint64_t* ws, aclOpExecutor** ex) {
            return aclnnConvolutionGetWorkspaceSize(
                xt, wt, bt ? bt.t : nullptr, st_arr.arr, pd_arr.arr, dl_arr.arr,
                transposed, op_arr.arr, /*groups=*/1, ot, cube_math, ws, ex);
        },
        [&](void* ws, uint64_t wss, aclOpExecutor* ex, aclrtStream s) {
            return aclnnConvolution(ws, wss, ex, s);
        });
}

void rms_norm_2d(h3::DieContext& dc,
                 const void* x, const void* gamma, double eps,
                 void* y, void* rstd, aclDataType dt, int64_t rows, int64_t cols) {
    std::lock_guard<std::mutex> lk(h3::g_opapi_mutex());
    TensorRAII xt(nd(const_cast<void*>(x), dt, {rows, cols}));
    TensorRAII gt(nd(const_cast<void*>(gamma), dt, {cols}));
    TensorRAII yt(nd(y, dt, {rows, cols}));
    TensorRAII rt(nd(rstd, ACL_FLOAT, {rows, 1}));
    run_op_locked(dc, "aclnnRmsNorm",
        [&](uint64_t* ws, aclOpExecutor** ex) {
            return aclnnRmsNormGetWorkspaceSize(xt, gt, eps, yt, rt, ws, ex);
        },
        [&](void* ws, uint64_t wss, aclOpExecutor* ex, aclrtStream s) {
            return aclnnRmsNorm(ws, wss, ex, s);
        });
}

void layer_norm_2d(h3::DieContext& dc,
                   const void* x, const void* w, const void* b, double eps,
                   void* y, void* mean_buf, void* rstd_buf,
                   aclDataType dt, int64_t rows, int64_t cols) {
    std::lock_guard<std::mutex> lk(h3::g_opapi_mutex());
    TensorRAII xt(nd(const_cast<void*>(x), dt, {rows, cols}));
    TensorRAII wt(w ? nd(const_cast<void*>(w), dt, {cols}) : nullptr);
    TensorRAII bt(b ? nd(const_cast<void*>(b), dt, {cols}) : nullptr);
    TensorRAII yt(nd(y, dt, {rows, cols}));
    TensorRAII mt(mean_buf ? nd(mean_buf, ACL_FLOAT, {rows, 1}) : nullptr);
    TensorRAII rt(rstd_buf ? nd(rstd_buf, ACL_FLOAT, {rows, 1}) : nullptr);
    IntArray ns_arr({cols});
    run_op_locked(dc, "aclnnLayerNorm",
        [&](uint64_t* ws, aclOpExecutor** ex) {
            return aclnnLayerNormGetWorkspaceSize(
                xt, ns_arr.arr, wt ? wt.t : nullptr, bt ? bt.t : nullptr, eps, yt,
                mt ? mt.t : nullptr, rt ? rt.t : nullptr, ws, ex);
        },
        [&](void* ws, uint64_t wss, aclOpExecutor* ex, aclrtStream s) {
            return aclnnLayerNorm(ws, wss, ex, s);
        });
}

void gelu_tanh(h3::DieContext& dc, const void* x, void* y, aclDataType dt, const std::vector<int64_t>& shape) {
    std::lock_guard<std::mutex> lk(h3::g_opapi_mutex());
    TensorRAII xt(nd(const_cast<void*>(x), dt, shape));
    TensorRAII yt(nd(y, dt, shape));
    run_op_locked(dc, "aclnnGeluV2(tanh)",
        [&](uint64_t* ws, aclOpExecutor** ex) {
            return aclnnGeluV2GetWorkspaceSize(xt, /*approximate=*/1, yt, ws, ex);
        },
        [&](void* ws, uint64_t wss, aclOpExecutor* ex, aclrtStream s) {
            return aclnnGeluV2(ws, wss, ex, s);
        });
}

void gelu_exact(h3::DieContext& dc, const void* x, void* y, aclDataType dt, const std::vector<int64_t>& shape) {
    std::lock_guard<std::mutex> lk(h3::g_opapi_mutex());
    TensorRAII xt(nd(const_cast<void*>(x), dt, shape));
    TensorRAII yt(nd(y, dt, shape));
    run_op_locked(dc, "aclnnGeluV2(exact)",
        [&](uint64_t* ws, aclOpExecutor** ex) {
            return aclnnGeluV2GetWorkspaceSize(xt, /*approximate=*/0, yt, ws, ex);
        },
        [&](void* ws, uint64_t wss, aclOpExecutor* ex, aclrtStream s) {
            return aclnnGeluV2(ws, wss, ex, s);
        });
}

void silu_op(h3::DieContext& dc, const void* x, void* y, aclDataType dt, const std::vector<int64_t>& shape) {
    std::lock_guard<std::mutex> lk(h3::g_opapi_mutex());
    TensorRAII xt(nd(const_cast<void*>(x), dt, shape));
    TensorRAII yt(nd(y, dt, shape));
    run_op_locked(dc, "aclnnSilu",
        [&](uint64_t* ws, aclOpExecutor** ex) {
            return aclnnSiluGetWorkspaceSize(xt, yt, ws, ex);
        },
        [&](void* ws, uint64_t wss, aclOpExecutor* ex, aclrtStream s) {
            return aclnnSilu(ws, wss, ex, s);
        });
}

void add_op(h3::DieContext& dc, const void* a, const void* b, void* y, aclDataType dt, const std::vector<int64_t>& shape) {
    add_broadcast_op(dc, a, shape, b, shape, y, shape, dt);
}

void add_broadcast_op(h3::DieContext& dc,
                      const void* a, const std::vector<int64_t>& ashape,
                      const void* b, const std::vector<int64_t>& bshape,
                      void* y, const std::vector<int64_t>& yshape, aclDataType dt) {
    std::lock_guard<std::mutex> lk(h3::g_opapi_mutex());
    TensorRAII at(nd(const_cast<void*>(a), dt, ashape));
    TensorRAII bt(nd(const_cast<void*>(b), dt, bshape));
    TensorRAII yt(nd(y, dt, yshape));
    Scalar alpha(1.0f);
    run_op_locked(dc, "aclnnAdd",
        [&](uint64_t* ws, aclOpExecutor** ex) {
            return aclnnAddGetWorkspaceSize(at, bt, alpha.s, yt, ws, ex);
        },
        [&](void* ws, uint64_t wss, aclOpExecutor* ex, aclrtStream s) {
            return aclnnAdd(ws, wss, ex, s);
        });
}

void mul_op(h3::DieContext& dc, const void* a, const void* b, void* y, aclDataType dt, const std::vector<int64_t>& shape) {
    std::lock_guard<std::mutex> lk(h3::g_opapi_mutex());
    TensorRAII at(nd(const_cast<void*>(a), dt, shape));
    TensorRAII bt(nd(const_cast<void*>(b), dt, shape));
    TensorRAII yt(nd(y, dt, shape));
    run_op_locked(dc, "aclnnMul",
        [&](uint64_t* ws, aclOpExecutor** ex) {
            return aclnnMulGetWorkspaceSize(at, bt, yt, ws, ex);
        },
        [&](void* ws, uint64_t wss, aclOpExecutor* ex, aclrtStream s) {
            return aclnnMul(ws, wss, ex, s);
        });
}

void muls_op(h3::DieContext& dc, const void* a, float scalar, void* y, aclDataType dt, const std::vector<int64_t>& shape) {
    std::lock_guard<std::mutex> lk(h3::g_opapi_mutex());
    TensorRAII at(nd(const_cast<void*>(a), dt, shape));
    TensorRAII yt(nd(y, dt, shape));
    Scalar sc(scalar);
    run_op_locked(dc, "aclnnMuls",
        [&](uint64_t* ws, aclOpExecutor** ex) {
            return aclnnMulsGetWorkspaceSize(at, sc.s, yt, ws, ex);
        },
        [&](void* ws, uint64_t wss, aclOpExecutor* ex, aclrtStream s) {
            return aclnnMuls(ws, wss, ex, s);
        });
}

void addcmul_op(h3::DieContext& dc,
                const void* res, const std::vector<int64_t>& rshape,
                const void* t1, const std::vector<int64_t>& s1,
                const void* t2, const std::vector<int64_t>& s2,
                void* out, const std::vector<int64_t>& oshape, aclDataType dt) {
    std::lock_guard<std::mutex> lk(h3::g_opapi_mutex());
    TensorRAII rt(nd(const_cast<void*>(res), dt, rshape));
    TensorRAII a1(nd(const_cast<void*>(t1), dt, s1));
    TensorRAII a2(nd(const_cast<void*>(t2), dt, s2));
    TensorRAII ot(nd(out, dt, oshape));
    Scalar val(1.0f);
    run_op_locked(dc, "aclnnAddcmul",
        [&](uint64_t* ws, aclOpExecutor** ex) {
            return aclnnAddcmulGetWorkspaceSize(rt, a1, a2, val.s, ot, ws, ex);
        },
        [&](void* ws, uint64_t wss, aclOpExecutor* ex, aclrtStream s) {
            return aclnnAddcmul(ws, wss, ex, s);
        });
}

void cast_op(h3::DieContext& dc, const void* src, aclDataType sdt,
             void* dst, aclDataType ddt, const std::vector<int64_t>& shape) {
    std::lock_guard<std::mutex> lk(h3::g_opapi_mutex());
    TensorRAII st(nd(const_cast<void*>(src), sdt, shape));
    TensorRAII dt_t(nd(dst, ddt, shape));
    run_op_locked(dc, "aclnnCast",
        [&](uint64_t* ws, aclOpExecutor** ex) {
            return aclnnCastGetWorkspaceSize(st, ddt, dt_t, ws, ex);
        },
        [&](void* ws, uint64_t wss, aclOpExecutor* ex, aclrtStream s) {
            return aclnnCast(ws, wss, ex, s);
        });
}

void mm_op(h3::DieContext& dc,
           const void* a, aclDataType adt, const std::vector<int64_t>& ashape,
           const void* b, aclDataType bdt, const std::vector<int64_t>& bshape,
           void* c, aclDataType cdt, const std::vector<int64_t>& cshape, bool trans_b) {
    std::lock_guard<std::mutex> lk(h3::g_opapi_mutex());
    aclTensor* bt = nullptr;
    if (trans_b) {
        int64_t view[2] = {bshape[1], bshape[0]};
        int64_t strides[2] = {1, bshape[1]};
        bt = aclCreateTensor(view, 2, bdt, strides, 0, ACL_FORMAT_ND, bshape.data(), 2,
                             const_cast<void*>(b));
    } else {
        bt = nd(const_cast<void*>(b), bdt, bshape);
    }
    TensorRAII br(bt);
    TensorRAII at(nd(const_cast<void*>(a), adt, ashape));
    TensorRAII ct(nd(c, cdt, cshape));
    int8_t cube_math = 1;
    run_op_locked(dc, "aclnnMm",
        [&](uint64_t* ws, aclOpExecutor** ex) {
            return aclnnMmGetWorkspaceSize(at, br, ct, cube_math, ws, ex);
        },
        [&](void* ws, uint64_t wss, aclOpExecutor* ex, aclrtStream s) {
            return aclnnMm(ws, wss, ex, s);
        });
}

void pfa_bnsd(h3::DieContext& dc,
              const void* q_bnsd_f16, const void* k_bnsd_f16, const void* v_bnsd_f16,
              const void* mask_u8, void* out_bnsd_f16,
              int64_t H, int64_t Sq, int64_t Skv, int64_t Dh,
              int64_t H_kv, double scale, bool causal) {
    if (H <= 0 || Sq <= 0 || Skv <= 0 || Dh <= 0) return;
    if (H_kv <= 0) H_kv = H;
    const double sc = (scale > 0.0) ? scale : (1.0 / std::sqrt(static_cast<double>(Dh)));
    std::lock_guard<std::mutex> lk(h3::g_opapi_mutex());
    TensorRAII qt(nd(const_cast<void*>(q_bnsd_f16), ACL_FLOAT16, {1, H, Sq, Dh}));
    TensorRAII kt(nd(const_cast<void*>(k_bnsd_f16), ACL_FLOAT16, {1, H_kv, Skv, Dh}));
    TensorRAII vt(nd(const_cast<void*>(v_bnsd_f16), ACL_FLOAT16, {1, H_kv, Skv, Dh}));
    TensorRAII ot(nd(out_bnsd_f16, ACL_FLOAT16, {1, H, Sq, Dh}));
    TensorRAII mt(mask_u8 ? nd(const_cast<void*>(mask_u8), ACL_BOOL, {Sq, Skv}) : nullptr);
    char layout[] = "BNSD";
    int64_t next_tokens = causal ? 0 : 2147483647;
    run_op_locked(dc, "aclnnPromptFlashAttentionV3",
        [&](uint64_t* ws, aclOpExecutor** ex) {
            return aclnnPromptFlashAttentionV3GetWorkspaceSize(
                qt, kt, vt,
                nullptr, mt ? mt.t : nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, nullptr,
                H, sc, 2147483647, next_tokens, layout, H_kv,
                /*sparseMode=*/0, /*innerPrecise=*/1,
                ot, ws, ex);
        },
        [&](void* ws, uint64_t wss, aclOpExecutor* ex, aclrtStream s) {
            return aclnnPromptFlashAttentionV3(ws, wss, ex, s);
        });
}

void permute_4d(h3::DieContext& dc, const void* x, void* y, aclDataType dt,
                const std::vector<int64_t>& in_shape,
                const std::vector<int64_t>& dims,
                const std::vector<int64_t>& out_shape) {
    std::lock_guard<std::mutex> lk(h3::g_opapi_mutex());
    TensorRAII xt(nd(const_cast<void*>(x), dt, in_shape));
    TensorRAII yt(nd(y, dt, out_shape));
    IntArray d_arr(dims);
    run_op_locked(dc, "aclnnPermute",
        [&](uint64_t* ws, aclOpExecutor** ex) {
            return aclnnPermuteGetWorkspaceSize(xt, d_arr.arr, yt, ws, ex);
        },
        [&](void* ws, uint64_t wss, aclOpExecutor* ex, aclrtStream s) {
            return aclnnPermute(ws, wss, ex, s);
        });
}

} // namespace h3m2

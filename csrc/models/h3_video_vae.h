#pragma once
// MiniMax-H3 Video VAE (Encoder F16/F32 + 36L ViT3D INT8 ConvRot Decoder).
//
// Faithful to refs_code/ComfyUI/comfy/ldm/minimax/vae.py:
//   - Encoder: Causal 3D ResNet (128->256->512->1024->1024->48), TemporalIsolatedGroupNorm(32, eps=1e-6),
//              spatial tiling (tile_size=256, tile_overlap_min=64), temporal clip_length=17 / token_drop=3,
//              handles both T==1 images and T>=2 videos, normalizes by (mean - latents_mean)/latents_std.
//   - Decoder: post_quant_conv -> ViT3DDecoder (36L INT8 ConvRot NZ-B, D=2048, H=32, Dh=64, FF=8192,
//              QK non-affine RMSNorm + 3D mRoPE theta=100 ratio=0.75 + SwiGLU + residual*1 + out*scale),
//              spatial tiling (tile_size=256, tile_overlap_min=64) and temporal overlap-blending
//              (clip_length=17, token_drop=3, frame_overlap=5) in pre-finalized pixel space, then ImageNet
//              denorm + clamp [0, 1].

#include "acl_env.h"
#include "linear_nz.h"
#include "op_cache.h"
#include "weight_loader.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace h3 {

struct VideoVaeEncodeOut {
    std::vector<float> latents; // [B, 24, T_lat, H_lat, W_lat]
    int64_t B = 0, T = 0, H = 0, W = 0;
    bool ok = false;
};

using VideoVaeLatent = VideoVaeEncodeOut;

struct VideoVaeDecodeOut {
    std::vector<float> rgb; // [B, 3, T_out, H_out, W_out] in [-1, 1]
    int64_t B = 0, T = 0, F = 0, H = 0, W = 0;
    bool ok = false;
};

using VideoVaeRgb = VideoVaeDecodeOut;

class H3_API VideoVae {
public:
    VideoVae() = default;
    ~VideoVae();
    VideoVae(const VideoVae&) = delete;
    VideoVae& operator=(const VideoVae&) = delete;

    // Load all Video VAE weights from h3_video_vae_nz.h3bin onto `die`.
    bool load(AclEnv& env, int die, const std::string& h3bin_path);

    // Explicitly free all device allocations and close the weight file.
    void unload();

    // Encode RGB video/image [B, 3, T, H, W] FP32 in [-1, 1] (T >= 1; H,W multiples of 16).
    bool encode(AclEnv& env, int die, const float* x_host,
                int64_t B, int64_t T, int64_t H, int64_t W,
                VideoVaeEncodeOut& out, double* elapsed_s = nullptr);

    // Decode normalized latent [B, 24, T, H, W] FP32 -> RGB [B, 3, T_out, H*16, W*16] in [0, 1].
    bool decode(AclEnv& env, int die, const float* z_host,
                int64_t B, int64_t T, int64_t H, int64_t W,
                VideoVaeDecodeOut& out, double* elapsed_s = nullptr);

    const std::string& last_error() const { return last_err_; }

    // Helpers for tile/frame planning (exposed for tests).
    static int64_t decode_output_frames(int64_t z_len);

private:
    struct DecBlock {
        QuantLinearWeight to_qkv;
        void* to_qkv_b = nullptr; // F32 [6144]
        QuantLinearWeight to_out;
        void* to_out_b = nullptr; // F32 [2048]
        QuantLinearWeight ff_w1;
        void* ff_w1_b  = nullptr; // F32 [16384]
        QuantLinearWeight ff_w2;
        void* ff_w2_b  = nullptr; // F32 [2048]
        void* norm1_w  = nullptr; // F32 [2048]
        void* norm2_w  = nullptr; // F32 [2048]
        void* scale1   = nullptr; // F32 [2048]
        void* scale2   = nullptr; // F32 [2048]
    };

    // Single spatial tile, single temporal clip encoder -> moments [1, 48, T_lat, H/16, W/16].
    std::vector<float> encode_tile_moments(DieContext& dc, const std::vector<float>& x_norm,
                                           int64_t T, int64_t H, int64_t W, int64_t& T_lat_out);
    // Spatial tiled encode of a single temporal clip (normalized pixels).
    std::vector<float> encode_clip_tiled(DieContext& dc, const std::vector<float>& x_norm,
                                         int64_t T, int64_t H, int64_t W, int64_t& T_lat_out);

    // Single spatial tile, single temporal clip decoder -> PRE-FINALIZED [3, T_c*4, H_t*16, W_t*16].
    std::vector<float> decode_tile_raw(AclEnv& env, DieContext& dc, const float* z_denorm,
                                       int64_t T_c, int64_t H_t, int64_t W_t);
    // Spatial tiled decode of a single temporal clip -> PRE-FINALIZED [3, f_hi - f_lo, H*16, W*16].
    std::vector<float> decode_clip_tiled(AclEnv& env, DieContext& dc, const float* z_denorm,
                                         int64_t T_c, int64_t H, int64_t W,
                                         int64_t f_lo, int64_t f_hi);

    void* dev_ptr(const std::string& name) const;
    void* dev_conv_t1_ptr(const std::string& name); // cached last-temporal-tap FP16 weight for T==1
    void release_device();

    WeightLoader loader_;
    int die_ = -1;
    std::unordered_map<std::string, void*> dev_;
    std::unordered_map<std::string, void*> dev_conv_t1_;
    std::vector<DecBlock> blocks_;
    OpCache op_cache_;
    std::string last_err_;
};

} // namespace h3

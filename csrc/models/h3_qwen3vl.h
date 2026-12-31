#pragma once
// MiniMax-H3 Qwen3-VL-32B Text + Vision Encoder (50L LM INT8 ConvRot + 27L Vision F16 + DeepStack).
//
// Faithful to refs_code/ComfyUI/comfy/text_encoders/{minimax,qwen3vl,qwen_vl,qwen35,llama}.py:
//   - No chat template, no final norm; extracts hidden states directly after LM layer 49 (layer-50 output).
//   - Images: smart_resize(factor=32, min_pixels=3136, max_pixels=12845056), bilinear align_corners=False,
//             mean/std=0.5, 2-frame temporal repeat -> 27L Vision Encoder (D=1152, H=16, Dh=72, MLP=4304,
//             GELU tanh) -> main merger (preshuffle LN + GELU exact) + 3 DeepStack mergers at vision
//             layers [8, 16, 24] (postshuffle LN + GELU exact).
//   - LM: 50L (D=5120, H=64, H_kv=8, Dh=128, FF=25600, eps=1e-6), INT8 ConvRot256 FRACTAL_NZ_B,
//         Q/K RMSNorm, interleaved 3D mRoPE (theta=5e6, dims=[24,20,20]), causal GQA, DeepStack injection
//         after LM layers 0, 1, 2 at visual token positions.
//   - token_tags: 1 default; 0 for every expanded image span AND immediately flanking
//                 VISION_START (151652) / VISION_END (151653).
//   - .h3cond SHA-256 disk cache (byte-exact save & reload).

#include "acl_env.h"
#include "linear_nz.h"
#include "op_cache.h"
#include "weight_loader.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace h3 {

struct Qwen3VLImage {
    std::vector<float> rgb; // [H, W, 3] FP32 in [0, 1], row-major HWC
    int64_t height = 0;
    int64_t width = 0;
};
using QwenImageInput = Qwen3VLImage;

struct Qwen3VLOut {
    std::vector<float> text_embeds; // [seq_len, 5120] FP32
    std::vector<int64_t> token_tags; // [seq_len] int64 (1=text, 0=vision_start/image/vision_end)
    int32_t seq_len = 0;
    int32_t hidden_dim = 5120;
    std::array<uint8_t, 32> sha256{};
    bool ok = false;
};
using QwenConditioning = Qwen3VLOut;

struct H3CondCache {
    struct RefLat {
        int32_t t = 0;
        int32_t h = 0;
        int32_t w = 0;
        std::vector<float> latent; // [24, t, h, w] FP32
    };
    int32_t text_len = 0;
    std::vector<float> text_embeds;       // [text_len, 5120] FP32
    std::vector<int64_t> token_tags;      // [text_len] INT64
    std::vector<RefLat> ref_latents;      // 0..4 reference image latents
    std::array<uint8_t, 32> sha256{};     // prompt/key or payload SHA-256
    std::array<uint8_t, 16> weight_fingerprint{}; // O(1) header+tail fingerprint of weights
    uint32_t ref_image_mode = 0;          // 0=normal, 1=first_last, etc.
};

H3_API bool save_h3cond(const std::string& path, const H3CondCache& cond);
H3_API bool load_h3cond(const std::string& path, H3CondCache& cond);

class H3_API Qwen3VL {
public:
    static constexpr int32_t kVisionStartId = 151652;
    static constexpr int32_t kVisionEndId   = 151653;
    static constexpr int32_t kImagePadId    = 151655;
    static constexpr int32_t kPadId         = 151643;

    Qwen3VL() = default;
    ~Qwen3VL();
    Qwen3VL(const Qwen3VL&) = delete;
    Qwen3VL& operator=(const Qwen3VL&) = delete;

    // Load Qwen3-VL weights from h3_qwen3vl_nz.h3bin onto `die`.
    // embed_tokens.weight stays host-mmap'd (saves 1.56 GiB HBM); all visual + 50L LM weights live on device.
    bool load(AclEnv& env, int die, const std::string& h3bin_path);

    // Explicitly free all device memory and close the weight file.
    void unload();

    // Run Vision Encoder + 50L LM on pre-tokenized IDs + optional Ref2VA images.
    // Each kImagePadId (151655) in `token_ids` consumes the next image in `images` and expands it
    // into (grid_h/2)*(grid_w/2) visual tokens.
    bool encode_tokens(AclEnv& env, int die,
                       const std::vector<int64_t>& token_ids,
                       const std::vector<Qwen3VLImage>& images,
                       Qwen3VLOut& out, double* elapsed_s = nullptr);
    bool encode_tokens(AclEnv& env, int die,
                       const std::vector<int32_t>& token_ids,
                       const std::vector<Qwen3VLImage>& images,
                       Qwen3VLOut& out, double* elapsed_s = nullptr);

    // Compute deterministic SHA-256 over token_ids + image dimensions/pixels (+ optional weight_fingerprint & mode).
    static std::array<uint8_t, 32> compute_key_sha256(const std::vector<int64_t>& token_ids,
                                                      const std::vector<QwenImageInput>& images);
    static std::array<uint8_t, 32> compute_key_sha256(const std::vector<int64_t>& token_ids,
                                                      const std::vector<QwenImageInput>& images,
                                                      const std::array<uint8_t, 16>& weight_fingerprint,
                                                      uint32_t ref_image_mode = 0);
    static std::string sha256_hex(const std::array<uint8_t, 32>& digest);

    // Byte-exact .h3cond disk cache save/load.
    static bool save_h3cond(const std::string& path, const Qwen3VLOut& cond);
    static bool load_h3cond(const std::string& path, QwenConditioning& cond,
                            const std::array<uint8_t, 32>* expected_sha256 = nullptr);

    // Smart resize helper (factor=32, min_pixels=3136, max_pixels=12845056).
    static void smart_resize(int64_t h, int64_t w, int64_t& out_h, int64_t& out_w,
                             int64_t factor = 32, int64_t min_pixels = 3136,
                             int64_t max_pixels = 12845056);

    const std::string& last_error() const { return last_err_; }

private:
    struct VisionBlock {
        void* norm1_w = nullptr; void* norm1_b = nullptr; // F16 [1152]
        void* norm2_w = nullptr; void* norm2_b = nullptr; // F16 [1152]
        void* qkv_w   = nullptr; void* qkv_b   = nullptr; // F16 [3456, 1152], [3456]
        void* proj_w  = nullptr; void* proj_b  = nullptr; // F16 [1152, 1152], [1152]
        void* fc1_w   = nullptr; void* fc1_b   = nullptr; // F16 [4304, 1152], [4304]
        void* fc2_w   = nullptr; void* fc2_b   = nullptr; // F16 [1152, 4304], [1152]
    };
    struct VisionMerger {
        void* norm_w = nullptr; void* norm_b = nullptr;   // F16 [1152] (main) or [4608] (deepstack)
        void* fc1_w  = nullptr; void* fc1_b  = nullptr;   // F16 [4608, 4608], [4608]
        void* fc2_w  = nullptr; void* fc2_b  = nullptr;   // F16 [5120, 4608], [5120]
        bool postshuffle = false;
    };
    struct LmLayer {
        void* in_ln_w   = nullptr; // F32 [5120] (pre-cast from F16 for FP32 residual stability)
        void* post_ln_w = nullptr; // F32 [5120]
        void* q_norm_w  = nullptr; // F16 [128]
        void* k_norm_w  = nullptr; // F16 [128]
        QuantLinearWeight q_proj;           // [8192, 5120]
        QuantLinearWeight k_proj;           // [1024, 5120]
        QuantLinearWeight v_proj;           // [1024, 5120]
        QuantLinearWeight o_proj;           // [5120, 8192]
        QuantLinearWeight gate_proj;        // [25600, 5120]
        QuantLinearWeight up_proj;          // [25600, 5120]
        QuantLinearWeight down_proj;        // [5120, 25600]
    };

    struct VisionEncoded {
        std::vector<float> merged;                 // [N_vis, 5120] FP32
        std::array<std::vector<float>, 3> deepstack; // 3x [N_vis, 5120] FP32
        int64_t grid_t = 1;
        int64_t grid_h = 0; // unmerged patch grid height
        int64_t grid_w = 0; // unmerged patch grid width
        int64_t n_vis  = 0; // (grid_h/2)*(grid_w/2)
    };

    VisionEncoded run_vision_single(DieContext& dc, const Qwen3VLImage& img);
    void run_merger(DieContext& dc, const VisionMerger& m, const void* x_f16,
                    int64_t seq_v, std::vector<float>& out_f32);

    void* dev_ptr(const std::string& name) const;
    void release_device();

    WeightLoader loader_;
    AclEnv* env_ = nullptr;
    std::weak_ptr<std::atomic<bool>> env_alive_;
    int die_ = -1;
    std::unordered_map<std::string, void*> dev_;
    const uint16_t* embed_tokens_host_ = nullptr; // [151936, 5120] F16 mmap'd
    const uint16_t* pos_embed_host_    = nullptr; // [2304, 1152] F16 mmap'd
    void* patch_embed_w_ = nullptr; // F16 [1152, 1536]
    void* patch_embed_b_ = nullptr; // F16 [1152]
    std::vector<VisionBlock> vis_blocks_;
    VisionMerger main_merger_;
    std::array<VisionMerger, 3> ds_mergers_;
    std::vector<LmLayer> lm_layers_;
    OpCache op_cache_;
    std::string last_err_;
};

} // namespace h3

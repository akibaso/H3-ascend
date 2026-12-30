#pragma once
// MiniMax-H3 20B DiT inference engine for 2x Ascend 310P3 (CANN 9.2.0).
// Matches ComfyUI/comfy/ldm/minimax/model.py (PackedLayout, 3D mRoPE,
// 2L TokenRefiner, AdaLN spline table, 50L DiTBlock, FinalLayer,
// Dual-Shift Euler sampling, CFG=1).

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace h3 {

// Model architecture constants (MiniMax-H3 20B Ref2VA).
constexpr int32_t kHidden = 5376;
constexpr int32_t kNumLayers = 50;
constexpr int32_t kRefinerLayers = 2;
constexpr int32_t kNumHeads = 56;
constexpr int32_t kHeadDim = 128;
constexpr int32_t kInnerDim = kNumHeads * kHeadDim;  // 7168
constexpr int32_t kFFN = 14336;
constexpr int32_t kVideoCh = 24;
constexpr int32_t kAudioCh = 32;
constexpr int32_t kTextDim = 5120;
constexpr int32_t kRotHalf = 48;  // 3 axes * 16 inv_freq
constexpr float kNormEps = 1e-5f;
constexpr float kVisualCondTimestep = 0.999f;
constexpr float kAudioCondTimestep = 1.0f;
constexpr double kFrameRescale = 5.0 / 3.0;
constexpr int32_t kFramePerToken[5] = {1, 4, 4, 4, 4};

// Dual-shift sigma remapping (ComfyUI time_shift_sigma).
double time_shift_sigma(double sigma, double from_shift, double to_shift);

// Shifted uniform grid of (steps + 1) sigmas descending [1.0, ..., 0.0].
std::vector<double> build_shifted_sigmas(int32_t steps, double shift);

enum class RefKind : int32_t {
    kImage = 0,
    kAudio = 1,
    kVideo = 2,
    kVideoAudio = 3,
};

struct RefBlock {
    RefKind kind = RefKind::kImage;
    int32_t latent_t = 1;      // 1 for kImage, >=1 for kVideo/kVideoAudio
    int32_t latent_h = 0;      // latent H (even, pixel H / 16)
    int32_t latent_w = 0;      // latent W (even, pixel W / 16)
    int32_t ref_audio_t = 0;   // audio latent frames (>0 for kAudio/kVideoAudio)
    // Video latent [24, latent_t, latent_h, latent_w] FP32 (row-major).
    std::vector<float> video_latent;
    // Audio latent [32, 2, ref_audio_t] FP32 (row-major, stereo channel-major).
    std::vector<float> audio_latent;
};

struct Segment {
    int32_t start = 0;
    int32_t stop = 0;
    std::string kind;   // text / cond / ref_img / ref_audio / audio / video
    int32_t kind_tag = 0;  // 0=video, 1=text, 2=audio
};

struct PackedLayout {
    int32_t seq_len = 0;
    int32_t text_len = 0;
    int32_t latent_t = 0;
    int32_t latent_h = 0;
    int32_t latent_w = 0;
    int32_t audio_t = 0;
    std::vector<double> position_ids;  // [seq_len * 3] FP64 (t, h, w)
    std::vector<int32_t> img_pos;
    std::vector<uint8_t> img_update;   // 1 = target video, 0 = ref/cond
    std::vector<int32_t> audio_pos;
    std::vector<uint8_t> audio_update; // 1 = target audio, 0 = ref/cond
    std::vector<Segment> segments;

    static PackedLayout build(int32_t text_len, int32_t latent_t,
                              int32_t latent_h, int32_t latent_w,
                              int32_t audio_t,
                              const std::vector<RefBlock>& refs);
};

struct DitInput {
    // Target video latent [24, latent_t, latent_h, latent_w] FP32.
    std::vector<float> x_latent;
    // Target audio latent [32, 2, audio_t] FP32.
    std::vector<float> audio_latent;
    // Text hidden states:
    //   text_embeds_refined == false: [text_len, 5120] raw Qwen3-VL FP32.
    //   text_embeds_refined == true:  [text_len, 5376] post-TokenRefiner FP32.
    std::vector<float> text_embeds;
    bool text_embeds_refined = false;
    // Per-text-token modality tags [text_len] (0=video_ref, 1=text, 2=audio_ref).
    std::vector<int64_t> token_tags;
    // Reference blocks (<Picture 1..4>, optional video/audio refs).
    std::vector<RefBlock> refs;

    int32_t latent_t = 0;
    int32_t latent_h = 0;
    int32_t latent_w = 0;
    int32_t audio_t = 0;

    float sigma = 0.5f;      // Video sigma in (0, 1]
    float shift_v = 12.0f;   // Video flow shift (12.0 default; 6.0 for 768p 8-step)
    float shift_a = 3.0f;    // Audio flow shift (3.0)
    int64_t seed = 0;        // Condition noise aug RNG seed
    bool visual_cond_noise_aug = true;
};

struct DitOutput {
    // ComfyUI velocity convention: v = -final_layer_out = dx/dsigma.
    // Euler step: x_next = x + (sigma_next - sigma) * v.
    std::vector<float> v_video;  // [24, latent_t, latent_h, latent_w] FP32
    std::vector<float> v_audio;  // [32, 2, audio_t] FP32
    double step_ms = 0.0;
};

struct DebugDump {
    std::string dir;
    // If true, final_v_video.bin / final_v_audio.bin store raw +head_out
    // (before ComfyUI negation); DitOutput always uses ComfyUI -head_out.
    bool raw_head_sign = false;
};

struct SampleConfig {
    int32_t steps = 8;
    float shift_v = 12.0f;
    float shift_a = 3.0f;
    int64_t seed = 0;
    bool visual_cond_noise_aug = true;
};

class H3DiTEngine {
public:
    H3DiTEngine() = default;
    ~H3DiTEngine();
    H3DiTEngine(const H3DiTEngine&) = delete;
    H3DiTEngine& operator=(const H3DiTEngine&) = delete;

    // Load packed .h3bin weights and initialize 1-die or 2-die SP-2 runtime.
    void init(const std::string& h3bin_path, bool enable_sp2 = true);

    // Release all NPU weights and scratch buffers (keeps object destructible).
    void unload();

    // Load online Turbo v1.1 LoRA (.h3lora H3BIN001, Regular Hadamard H4^4).
    // Replaces any previously loaded LoRA; safe to call after init().
    void load_lora(const std::string& h3lora_path);

    // Unload active online LoRA weights and free their HBM.
    void clear_lora();

    // True if an online LoRA is currently active.
    bool has_lora() const;

    // Device HBM bytes used by active LoRA weights on Die 0.
    size_t lora_bytes_per_die() const;

    // Run condition_proj + 2-layer TokenRefiner + final_norm on Die 0.
    // Input: [text_len, 5120] FP32 -> Output: [text_len, 5376] FP32.
    std::vector<float> run_token_refiner(const std::vector<float>& text_embeds_5120,
                                         int32_t text_len);

    // Single DiT denoising step. Returns ComfyUI velocity v = -head_out.
    DitOutput forward_step(const DitInput& in, const DebugDump* dump = nullptr);

    // Full Dual-Shift Euler sampling loop (CFG=1). Runs TokenRefiner once.
    // Updates x_video and x_audio in-place; returns per-step wall times (ms).
    std::vector<double> sample_euler(
        std::vector<float>& x_video,
        std::vector<float>& x_audio,
        const std::vector<float>& text_embeds,
        const std::vector<int64_t>& token_tags,
        const std::vector<RefBlock>& refs,
        int32_t latent_t, int32_t latent_h, int32_t latent_w, int32_t audio_t,
        const SampleConfig& cfg = {});

    // Convenience 8-step Turbo Euler wrapper (default shift_v=12, shift_a=3).
    std::vector<double> sample_turbo_8step(
        std::vector<float>& x_video,
        std::vector<float>& x_audio,
        const std::vector<float>& text_embeds,
        const std::vector<int64_t>& token_tags,
        const std::vector<RefBlock>& refs,
        int32_t latent_t, int32_t latent_h, int32_t latent_w, int32_t audio_t,
        int64_t seed = 0, float shift_v = 12.0f, float shift_a = 3.0f);

    bool is_sp2() const { return sp2_; }
    size_t weight_bytes_per_die() const;
    const std::string& last_error() const { return last_err_; }

private:
    struct Impl;
    Impl* impl_ = nullptr;
    bool sp2_ = false;
    std::string last_err_;
};

} // namespace h3

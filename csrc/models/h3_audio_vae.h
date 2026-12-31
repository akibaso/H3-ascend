#pragma once
// MiniMax-H3 Audio VAE decoder (BigVGAN, FP32) — pure C++17 / aclnn / K6.
//
// Faithful to refs_code/ComfyUI/comfy/ldm/minimax/audio_vae.py:
//   decode(z [B,32,2,T]) : permute -> [B*2,32,T], z = z*latents_std + latents_mean
//     dec_in_proj Conv1d(32->2048, k=1)
//     BigVGAN: conv_pre(2048->1024, k=7, p=3)
//       7 upsample stages (rates 5,5,2,2,2,2,2; kernels 9,9,4,4,4,4,4;
//       ConvTranspose1d, padding=(k-u)/2), each followed by 3x AMPBlock1
//       (resblock kernels 3,7,11 with dilations (1,3,5)), outputs averaged
//       over the 3 blocks (div by 3)
//     activation_post = Activation1d(SnakeBeta) at final channel width (8)
//     conv_post(8->1, k=7, p=3, no bias), clamp [-1, 1]
//     -> [B,2,L] at 32 kHz, L = T * 800

#include "acl_env.h"
#include "weight_loader.h"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace h3 {

struct AudioVaeOutput {
    std::vector<float> samples; // [B, 2, L] channel-major (ch0 L, ch1 L)
    int64_t batch = 0;
    int64_t length = 0; // L = T * 800
    bool ok = false;
};

class H3_API AudioVae {
public:
    AudioVae() = default;
    ~AudioVae();
    AudioVae(const AudioVae&) = delete;
    AudioVae& operator=(const AudioVae&) = delete;

    // Open the .h3bin and upload all tensors to `die` (0 or 1).
    bool load(AclEnv& env, int die, const std::string& h3bin_path);

    // Explicitly free all device memory and close the weight file.
    void unload();

    // Decode normalized latents z [B,32,2,T] (host FP32) -> stereo 32 kHz waveform.
    bool decode(AclEnv& env, int die, const float* z_host, int64_t B, int64_t T,
                AudioVaeOutput& out, double* elapsed_s = nullptr);

    // Write out as 16-bit PCM stereo WAV at 32 kHz (interleaved L,R).
    static bool write_wav_stereo_32k(const std::string& path, const float* samples_lr,
                                     int64_t num_frames);

    const std::string& last_error() const { return last_err_; }
    void* dev_ptr(const std::string& name) const;

private:
    WeightLoader loader_;
    AclEnv* env_ = nullptr;
    std::weak_ptr<std::atomic<bool>> env_alive_;
    int die_ = -1;
    std::unordered_map<std::string, void*> dev_;
    void release_device();
    std::string last_err_;
};

} // namespace h3

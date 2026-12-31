// csrc/cli/h3_ref2va_cli.cpp — Pure C++17 End-to-End MiniMax-H3 Ref2VA CLI
//
// Implements the full 3-phase Ascend Atlas 300I Duo lifecycle:
//   Phase 1 (encode):  Die 0 Qwen3-VL-32B || Die 1 Video VAE Enc -> SHA-256 .h3cond cache -> unload
//   Phase 2 (denoise): 2-Die SP-2 8-step Turbo DiT (Dual-Shift Euler, CFG=1) -> save latents -> unload
//   Phase 3 (decode):  Die 0 Video VAE Dec (clip_length=17, token_drop=3) || Die 1 Audio VAE Dec (FP32 32kHz)
//                      -> 32kHz stereo WAV + ffmpeg H.264/AAC MP4 mux
//
// When --phase all is selected, spawns clean isolated child invocations for
// encode -> denoise -> decode so NPU HBM is 100% OS-reclaimed between phases
// and AclEnv init/finalize never collides across H3DiTEngine and M2 models.

#include "acl_env.h"
#include "h3_audio_vae.h"
#include "h3_dit.h"
#include "h3_m2_common.h"
#include "h3_qwen3vl.h"
#include "h3_video_vae.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;

namespace {

// ---- Timing helper ----
struct WallTimer {
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    double elapsed_s() const {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
};

// ---- Pure C++17 FIPS-180-4 SHA-256 ----
class Sha256 {
public:
    Sha256() { reset(); }
    void reset() {
        h_ = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
              0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
        buf_len_ = 0;
        total_bits_ = 0;
    }
    void update(const void* data, size_t len) {
        const uint8_t* p = static_cast<const uint8_t*>(data);
        total_bits_ += static_cast<uint64_t>(len) * 8ULL;
        while (len > 0) {
            size_t take = std::min(len, 64 - buf_len_);
            std::memcpy(buf_.data() + buf_len_, p, take);
            buf_len_ += take;
            p += take;
            len -= take;
            if (buf_len_ == 64) {
                compress(buf_.data());
                buf_len_ = 0;
            }
        }
    }
    void update_str(const std::string& s) { update(s.data(), s.size()); }
    std::string final_hex() {
        uint8_t pad = 0x80;
        uint64_t bits = total_bits_;
        update(&pad, 1);
        uint8_t zero = 0;
        while (buf_len_ != 56) update(&zero, 1);
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) len_be[i] = static_cast<uint8_t>((bits >> (56 - 8 * i)) & 0xFF);
        update(len_be, 8);
        std::ostringstream oss;
        oss << std::hex << std::setfill('0');
        for (uint32_t w : h_) oss << std::setw(8) << w;
        return oss.str();
    }

private:
    static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }
    void compress(const uint8_t b[64]) {
        static constexpr uint32_t k[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(b[4*i]) << 24) | (static_cast<uint32_t>(b[4*i+1]) << 16) |
                   (static_cast<uint32_t>(b[4*i+2]) << 8) | static_cast<uint32_t>(b[4*i+3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i-15], 7) ^ rotr(w[i-15], 18) ^ (w[i-15] >> 3);
            uint32_t s1 = rotr(w[i-2], 17) ^ rotr(w[i-2], 19) ^ (w[i-2] >> 10);
            w[i] = w[i-16] + s0 + w[i-7] + s1;
        }
        uint32_t a=h_[0], bb=h_[1], c=h_[2], d=h_[3], e=h_[4], f=h_[5], g=h_[6], hh=h_[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = hh + S1 + ch + k[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & bb) ^ (a & c) ^ (bb & c);
            uint32_t t2 = S0 + maj;
            hh=g; g=f; f=e; e=d+t1; d=c; c=bb; bb=a; a=t1+t2;
        }
        h_[0]+=a; h_[1]+=bb; h_[2]+=c; h_[3]+=d; h_[4]+=e; h_[5]+=f; h_[6]+=g; h_[7]+=hh;
    }
    std::array<uint32_t, 8> h_{};
    std::array<uint8_t, 64> buf_{};
    size_t buf_len_ = 0;
    uint64_t total_bits_ = 0;
};

// ---- ComfyUI MiniMax-H3 frame/latent grid helpers ----
int32_t align_frame_count(int32_t n) {
    if (n < 5) n = 5;
    while (n % 17 != 5) ++n;
    return n;
}
int32_t video_latent_t(int32_t frame_count) {
    return (frame_count <= 5) ? 2 : ((frame_count - 5) / 17) * 5 + 2;
}
int32_t audio_latent_t(int32_t frame_count) {
    return static_cast<int32_t>(std::llround((static_cast<double>(frame_count) / 24.0) * 40.0));
}

// ---- Binary I/O + Tensor Stats ----
template <typename T>
std::vector<T> read_bin_vec(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Cannot open binary file: " + path);
    auto sz = f.tellg();
    if (sz < 0 || (static_cast<size_t>(sz) % sizeof(T)) != 0)
        throw std::runtime_error("Unexpected file size for " + path);
    f.seekg(0);
    std::vector<T> out(static_cast<size_t>(sz) / sizeof(T));
    if (!out.empty()) f.read(reinterpret_cast<char*>(out.data()), sz);
    if (!f) throw std::runtime_error("Read error on " + path);
    return out;
}

template <typename T>
void write_bin_vec(const std::string& path, const std::vector<T>& vec) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot create binary file: " + path);
    if (!vec.empty()) f.write(reinterpret_cast<const char*>(vec.data()), vec.size() * sizeof(T));
    if (!f) throw std::runtime_error("Write error on " + path);
}

struct TensorStats {
    size_t n = 0;
    size_t n_nan = 0;
    size_t n_inf = 0;
    float min_v = 0.0f;
    float max_v = 0.0f;
    double rms = 0.0;
};

TensorStats check_stats(const std::vector<float>& v) {
    TensorStats s;
    s.n = v.size();
    if (v.empty()) return s;
    s.min_v = 1e30f;
    s.max_v = -1e30f;
    double sum2 = 0.0;
    for (float x : v) {
        if (std::isnan(x)) { ++s.n_nan; continue; }
        if (std::isinf(x)) { ++s.n_inf; continue; }
        if (x < s.min_v) s.min_v = x;
        if (x > s.max_v) s.max_v = x;
        sum2 += static_cast<double>(x) * static_cast<double>(x);
    }
    size_t valid = s.n - s.n_nan - s.n_inf;
    s.rms = valid ? std::sqrt(sum2 / static_cast<double>(valid)) : 0.0;
    return s;
}

// ---- Environment / JSON / safe subprocess helpers ----
std::string env_or(const char* name, const std::string& fallback) {
    const char* v = std::getenv(name);
    return (v && v[0] != '\0') ? std::string(v) : fallback;
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out += static_cast<char>(c);
                }
        }
    }
    return out;
}

std::string normalize_ffmpeg_path(const std::string& path) {
    if (!path.empty() && path[0] == '-') return "./" + path;
    return path;
}

struct SubprocessPipe {
    pid_t pid = -1;
    FILE* stream = nullptr;

    SubprocessPipe() = default;
    SubprocessPipe(const SubprocessPipe&) = delete;
    SubprocessPipe& operator=(const SubprocessPipe&) = delete;
    SubprocessPipe(SubprocessPipe&& o) noexcept : pid(o.pid), stream(o.stream) {
        o.pid = -1;
        o.stream = nullptr;
    }
    SubprocessPipe& operator=(SubprocessPipe&& o) noexcept {
        if (this != &o) {
            if (stream || pid > 0) close_and_wait();
            pid = o.pid;
            stream = o.stream;
            o.pid = -1;
            o.stream = nullptr;
        }
        return *this;
    }

    static SubprocessPipe spawn(const std::vector<std::string>& argv, bool write_stdin) {
        int pipefd[2];
        if (::pipe(pipefd) != 0) throw std::runtime_error("pipe() failed");
        pid_t pid = ::fork();
        if (pid < 0) {
            ::close(pipefd[0]);
            ::close(pipefd[1]);
            throw std::runtime_error("fork() failed");
        }
        if (pid == 0) {
            if (write_stdin) {
                ::close(pipefd[1]);
                ::dup2(pipefd[0], STDIN_FILENO);
                ::close(pipefd[0]);
            } else {
                ::close(pipefd[0]);
                ::dup2(pipefd[1], STDOUT_FILENO);
                ::close(pipefd[1]);
            }
            std::vector<char*> cargv;
            cargv.reserve(argv.size() + 1);
            for (const auto& a : argv) cargv.push_back(const_cast<char*>(a.c_str()));
            cargv.push_back(nullptr);
            ::execvp(cargv[0], cargv.data());
            std::perror("execvp");
            _exit(127);
        }
        SubprocessPipe sp;
        sp.pid = pid;
        if (write_stdin) {
            ::close(pipefd[0]);
            sp.stream = ::fdopen(pipefd[1], "wb");
        } else {
            ::close(pipefd[1]);
            sp.stream = ::fdopen(pipefd[0], "rb");
        }
        if (!sp.stream) {
            ::close(write_stdin ? pipefd[1] : pipefd[0]);
            int st = 0;
            ::waitpid(pid, &st, 0);
            throw std::runtime_error("fdopen() failed");
        }
        return sp;
    }

    int close_and_wait() {
        if (stream) {
            std::fclose(stream);
            stream = nullptr;
        }
        if (pid > 0) {
            int status = 0;
            ::waitpid(pid, &status, 0);
            pid = -1;
            if (WIFEXITED(status)) return WEXITSTATUS(status);
            return -1;
        }
        return 0;
    }

    ~SubprocessPipe() {
        if (stream || pid > 0) close_and_wait();
    }
};

// ---- Image loading & ref_image_size resizing via ffmpeg/ffprobe ----
std::pair<int32_t, int32_t> probe_image_size(const std::string& path) {
    auto sp = SubprocessPipe::spawn({
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height",
        "-of", "csv=s=x:p=0",
        normalize_ffmpeg_path(path)
    }, /*write_stdin=*/false);
    char buf[128] = {0};
    std::string out;
    while (std::fgets(buf, sizeof(buf), sp.stream)) out += buf;
    int rc = sp.close_and_wait();
    if (rc != 0) throw std::runtime_error("ffprobe failed for " + path);
    int w = 0, h = 0;
    if (std::sscanf(out.c_str(), "%dx%d", &w, &h) != 2 || w <= 0 || h <= 0)
        throw std::runtime_error("Cannot parse image size from ffprobe output: " + out);
    return {w, h};
}

h3::Qwen3VLImage load_and_resize_ref_image(const std::string& path,
                                           int32_t target_w, int32_t target_h,
                                           const std::string& ref_size_mode) {
    auto [ow, oh] = probe_image_size(path);
    double scale = 1.0;
    if (ref_size_mode == "match") {
        scale = std::min(1.0, std::sqrt(static_cast<double>(target_w * target_h) /
                                        static_cast<double>(ow * oh)));
    } else if (ref_size_mode == "max") {
        scale = std::min(1.0, 2048.0 / static_cast<double>(std::min(ow, oh)));
    } else {
        throw std::runtime_error("Unknown --ref-image-size: " + ref_size_mode);
    }
    int32_t tw = std::max<int32_t>(32, static_cast<int32_t>(std::llround(ow * scale / 32.0)) * 32);
    int32_t th = std::max<int32_t>(32, static_cast<int32_t>(std::llround(oh * scale / 32.0)) * 32);

    auto sp = SubprocessPipe::spawn({
        "ffmpeg", "-v", "error",
        "-i", normalize_ffmpeg_path(path),
        "-vf", "scale=" + std::to_string(tw) + ":" + std::to_string(th) + ":flags=lanczos",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-"
    }, /*write_stdin=*/false);
    const size_t nbytes = static_cast<size_t>(tw) * th * 3;
    std::vector<uint8_t> raw(nbytes);
    size_t got = 0;
    while (got < nbytes) {
        size_t n = std::fread(raw.data() + got, 1, nbytes - got, sp.stream);
        if (n == 0) break;
        got += n;
    }
    int rc = sp.close_and_wait();
    if (rc != 0 || got != nbytes)
        throw std::runtime_error("ffmpeg image decode incomplete for " + path +
                                 " (got " + std::to_string(got) + "/" + std::to_string(nbytes) + ")");

    h3::Qwen3VLImage img;
    img.width = tw;
    img.height = th;
    img.rgb.resize(nbytes);
    for (size_t i = 0; i < nbytes; ++i) img.rgb[i] = static_cast<float>(raw[i]) / 255.0f;
    std::fprintf(stderr, "[phase1] loaded ref image %s: %dx%d -> %dx%d (mode=%s)\n",
                 path.c_str(), ow, oh, tw, th, ref_size_mode.c_str());
    return img;
}

// ---- Minimal manifest.json parser for prepare_ref2va_inputs.py bundle ----
// Supports JSON with "images": [ {"file": "img_0.bin", "height": H, "width": W}, ... ]
// and optional "raw_ids_file": "raw_ids.bin" (or "input_ids.bin").
struct InputBundle {
    std::vector<int64_t> raw_ids;
    std::vector<h3::Qwen3VLImage> images;
};

static std::string read_text_file(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("Cannot open text file: " + path);
    std::ostringstream oss;
    oss << f.rdbuf();
    return oss.str();
}

static bool extract_json_string(const std::string& s, const std::string& key, size_t from, size_t to, std::string& out) {
    std::string pat = "\"" + key + "\"";
    size_t pos = s.find(pat, from);
    if (pos == std::string::npos || pos >= to) return false;
    pos = s.find(':', pos + pat.size());
    if (pos == std::string::npos || pos >= to) return false;
    pos = s.find('"', pos + 1);
    if (pos == std::string::npos || pos >= to) return false;
    std::string res;
    bool esc = false;
    for (size_t i = pos + 1; i < to; ++i) {
        char c = s[i];
        if (esc) {
            switch (c) {
                case '"':  res.push_back('"'); break;
                case '\\': res.push_back('\\'); break;
                case '/':  res.push_back('/'); break;
                case 'b':  res.push_back('\b'); break;
                case 'f':  res.push_back('\f'); break;
                case 'n':  res.push_back('\n'); break;
                case 'r':  res.push_back('\r'); break;
                case 't':  res.push_back('\t'); break;
                default:   res.push_back(c); break;
            }
            esc = false;
            continue;
        }
        if (c == '\\') {
            esc = true;
            continue;
        }
        if (c == '"') {
            out = std::move(res);
            return true;
        }
        res.push_back(c);
    }
    return false;
}

static bool extract_json_int(const std::string& s, const std::string& key, size_t from, size_t to, int32_t& out) {
    std::string pat = "\"" + key + "\"";
    size_t pos = s.find(pat, from);
    if (pos == std::string::npos || pos >= to) return false;
    pos = s.find(':', pos + pat.size());
    if (pos == std::string::npos || pos >= to) return false;
    ++pos;
    while (pos < to && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\n' || s[pos] == '\r')) ++pos;
    if (pos >= to) return false;
    char* endp = nullptr;
    long v = std::strtol(s.c_str() + pos, &endp, 10);
    if (endp == s.c_str() + pos) return false;
    out = static_cast<int32_t>(v);
    return true;
}

InputBundle load_inputs_dir(const std::string& dir, int32_t target_w, int32_t target_h,
                            const std::string& ref_size_mode) {
    InputBundle b;
    fs::path root(dir);
    fs::path ids_path = root / "raw_ids.bin";
    if (!fs::exists(ids_path)) ids_path = root / "input_ids.bin";
    if (!fs::exists(ids_path))
        throw std::runtime_error("Neither raw_ids.bin nor input_ids.bin found in " + dir);
    b.raw_ids = read_bin_vec<int64_t>(ids_path.string());

    fs::path manifest_path = root / "manifest.json";
    if (!fs::exists(manifest_path))
        throw std::runtime_error("manifest.json not found in " + dir);
    std::string js = read_text_file(manifest_path.string());

    auto find_matching = [&](size_t open_pos, char open_ch, char close_ch) -> size_t {
        int depth = 0;
        bool in_str = false;
        for (size_t i = open_pos; i < js.size(); ++i) {
            char c = js[i];
            if (in_str) {
                if (c == '\\' && i + 1 < js.size()) { ++i; continue; }
                if (c == '"') in_str = false;
                continue;
            }
            if (c == '"') { in_str = true; continue; }
            if (c == open_ch) ++depth;
            else if (c == close_ch) {
                --depth;
                if (depth == 0) return i;
            }
        }
        return std::string::npos;
    };

    size_t arr_key = js.find("\"images\"");
    if (arr_key != std::string::npos) {
        size_t lb = js.find('[', arr_key);
        size_t rb = (lb != std::string::npos) ? find_matching(lb, '[', ']') : std::string::npos;
        if (lb != std::string::npos && rb != std::string::npos) {
            size_t cur = lb + 1;
            while (cur < rb) {
                size_t ob = js.find('{', cur);
                if (ob == std::string::npos || ob >= rb) break;
                size_t cb = find_matching(ob, '{', '}');
                if (cb == std::string::npos || cb > rb) break;
                std::string fname;
                int32_t h = 0, w = 0;
                bool has_file = extract_json_string(js, "qwen_img_file", ob, cb, fname) ||
                                extract_json_string(js, "file", ob, cb, fname) ||
                                extract_json_string(js, "path", ob, cb, fname);
                bool has_h = extract_json_int(js, "height", ob, cb, h) || extract_json_int(js, "h", ob, cb, h);
                bool has_w = extract_json_int(js, "width", ob, cb, w) || extract_json_int(js, "w", ob, cb, w);
                if (has_file) {
                    fs::path fp(fname);
                    if (fp.is_absolute()) {
                        throw std::runtime_error("manifest.json image path must be relative to inputs-dir: " + fname);
                    }
                    fs::path canon_root = fs::weakly_canonical(root);
                    fs::path canon_fp = fs::weakly_canonical(canon_root / fp);
                    auto rel = canon_fp.lexically_relative(canon_root);
                    if (rel.empty() || rel.native().rfind("..", 0) == 0) {
                        throw std::runtime_error("manifest.json image path escapes inputs-dir: " + fname);
                    }
                    fp = canon_fp;
                    if (fp.extension() == ".bin") {
                        if (!has_h || !has_w || h <= 0 || w <= 0)
                            throw std::runtime_error("manifest.json image bin entry missing height/width: " + fname);
                        h3::Qwen3VLImage img;
                        img.height = h;
                        img.width = w;
                        img.rgb = read_bin_vec<float>(fp.string());
                        if (img.rgb.size() != static_cast<size_t>(h) * w * 3)
                            throw std::runtime_error("Image bin size mismatch for " + fp.string());
                        std::fprintf(stderr, "[phase1] loaded pre-processed ref bin %s (%dx%d)\n",
                                     fp.c_str(), w, h);
                        b.images.push_back(std::move(img));
                    } else {
                        b.images.push_back(load_and_resize_ref_image(fp.string(), target_w, target_h, ref_size_mode));
                    }
                }
                cur = cb + 1;
            }
        }
    }
    return b;
}

// ---- CLI Configuration ----
struct CliConfig {
    std::string phase = "all"; // all | encode | denoise | decode
    std::string inputs_dir;
    std::string input_ids_path;
    std::vector<std::string> ref_img_paths;
    std::string ref_image_size = "match";

    std::string work_dir;
    std::string cache_dir;
    std::string cond_file;
    std::string out_mp4;

    std::string dit_weights;
    std::string lora_path;
    bool no_lora = false;
    std::string qwen_weights;
    std::string vvae_weights;
    std::string avae_weights;

    CliConfig() {
        const std::string wdir = env_or("H3_WEIGHTS_DIR", "./weights");
        work_dir     = env_or("H3_WORK_DIR", "./work_e2e");
        cache_dir    = env_or("H3_CACHE_DIR", "./cache");
        dit_weights  = env_or("H3_DIT_WEIGHTS", wdir + "/h3_ref2va_turbo8_nz.h3bin");
        lora_path    = env_or("H3_LORA_WEIGHTS", wdir + "/h3_turbo_v1_1_lora_fp16.h3lora");
        qwen_weights = env_or("H3_QWEN_WEIGHTS", wdir + "/h3_qwen3vl_nz.h3bin");
        vvae_weights = env_or("H3_VIDEO_VAE_WEIGHTS", wdir + "/h3_video_vae_nz.h3bin");
        avae_weights = env_or("H3_AUDIO_VAE_WEIGHTS", wdir + "/h3_audio_vae_fp32.h3bin");
    }

    int32_t width = 480;
    int32_t height = 832;
    int32_t frames = 124;
    int32_t steps = 8;
    double shift_v = 12.0;
    double shift_a = 3.0;
    double vel_sign = +1.0; // forward_step() returns ComfyUI -head_out = dx/dsigma (#149)
    int64_t seed = 42;
    bool single_die = false;
    bool no_cache = false;
    bool serial_encode = false;
    bool serial_decode = false;
    bool use_dit_sampler = false;
};

void print_usage(const char* prog) {
    std::fprintf(stderr,
        "Usage: %s [options]\n"
        "  --phase <all|encode|denoise|decode>   Pipeline phase (default: all)\n"
        "  --inputs-dir <dir>                    Bundle with raw_ids.bin + manifest.json + img_*.bin\n"
        "  --input-ids <path>                    Raw INT64 token IDs (with 151652, 151655, 151653)\n"
        "  --ref-img <png>                       Reference image path (repeatable, <Picture 1..N>)\n"
        "  --ref-image-size <match|max>          Ref image resize policy (default: match)\n"
        "  --work-dir <dir>                      Working dir for latents/wav/timing (env: H3_WORK_DIR, default: ./work_e2e)\n"
        "  --cache-dir <dir>                     .h3cond SHA-256 disk cache dir (env: H3_CACHE_DIR, default: ./cache)\n"
        "  --cond-file <path>                    Explicit .h3cond path (overrides SHA-256 cache path)\n"
        "  --out-mp4 <path>                      Output MP4 path (default: <work-dir>/output.mp4)\n"
        "  --width <int> --height <int>          Output resolution, multiples of 32 (default: 480x832)\n"
        "  --frames <int>                        Target frames @24fps, snapped to 17k+5 (default: 124)\n"
        "  --steps <int>                         Euler steps (default: 8)\n"
        "  --shift-v <double> --shift-a <double> Dual-shift sigmas (default: 12.0 / 3.0)\n"
        "  --vel-sign <double>                   Velocity sign multiplier for forward_step (default: +1.0)\n"
        "  --seed <int64>                        RNG seed (default: 42)\n"
        "  --single-die                          Run DiT on Die 0 only (default: 2-Die SP-2)\n"
        "  --no-cache                            Ignore existing .h3cond cache in Phase 1\n"
        "  --serial-encode / --serial-decode     Disable Die 0 || Die 1 parallelism in Phase 1/3\n"
        "  --use-dit-sampler                     Route Phase 2 through H3DiTEngine::sample_euler (auto-enabled when H3_TAYLOR_MODE>0)\n"
        "  --dit-weights / --qwen-weights / --vvae-weights / --avae-weights <path> (env: H3_WEIGHTS_DIR, default: ./weights)\n"
        "  --lora <path.h3lora>                  Online Turbo v1.1 LoRA sidecar (env: H3_LORA_WEIGHTS)\n"
        "  --no-lora                             Disable online LoRA sidecar\n"
        "\n"
        "Attention & acceleration env vars:\n"
        "  H3_USE_PFA_V3=1                       Fall back from default K7 H3FlashAttn2 to CANN PromptFlashAttentionV3 (Skv<=65536)\n"
        "  H3_SPARSE_ATTN=1                      Opt-in 3D spatiotemporal block-sparse attention (H3_SPARSE_WINDOW_T/STRIDE_T/DENSE_HEAD/DENSE_TAIL)\n"
        "  H3_TAYLOR_MODE=<0|1|2|3>              Opt-in TaylorSeer step caching (1/2=trunk-delta, 3=velocity; auto-enables --use-dit-sampler)\n"
        "  H3_SAGE_ATTN=1                        Opt-in K8 INT8 Q@K^T SageAttention (H3_SAGE_SMOOTH_K=1; slower than K7 on 310P3 PIPE_V)\n"
        "  H3_FORCE_1D_ALLGATHER=1               Force 1-die-safe serial K/V gather fallback instead of P2P SDMA\n"
        "  H3_VERIFY_WEIGHTS_CRC=1               Verify full multi-GB .h3bin payload CRC32 on load (header/index CRC always on)\n",
        prog);
}

CliConfig parse_args(int argc, char** argv) {
    CliConfig c;
    auto need = [&](int& i, const char* flag) -> std::string {
        if (i + 1 >= argc) throw std::runtime_error(std::string("Missing value for ") + flag);
        return argv[++i];
    };
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-h" || a == "--help") { print_usage(argv[0]); std::exit(0); }
        else if (a == "--phase") c.phase = need(i, "--phase");
        else if (a == "--inputs-dir") c.inputs_dir = need(i, "--inputs-dir");
        else if (a == "--input-ids") c.input_ids_path = need(i, "--input-ids");
        else if (a == "--ref-img") c.ref_img_paths.push_back(need(i, "--ref-img"));
        else if (a == "--ref-image-size") c.ref_image_size = need(i, "--ref-image-size");
        else if (a == "--work-dir") c.work_dir = need(i, "--work-dir");
        else if (a == "--cache-dir") c.cache_dir = need(i, "--cache-dir");
        else if (a == "--cond-file") c.cond_file = need(i, "--cond-file");
        else if (a == "--out-mp4") c.out_mp4 = need(i, "--out-mp4");
        else if (a == "--dit-weights") c.dit_weights = need(i, "--dit-weights");
        else if (a == "--lora") c.lora_path = need(i, "--lora");
        else if (a == "--no-lora") c.no_lora = true;
        else if (a == "--qwen-weights") c.qwen_weights = need(i, "--qwen-weights");
        else if (a == "--vvae-weights") c.vvae_weights = need(i, "--vvae-weights");
        else if (a == "--avae-weights") c.avae_weights = need(i, "--avae-weights");
        else if (a == "--width") c.width = std::stoi(need(i, "--width"));
        else if (a == "--height") c.height = std::stoi(need(i, "--height"));
        else if (a == "--frames") c.frames = std::stoi(need(i, "--frames"));
        else if (a == "--steps") c.steps = std::stoi(need(i, "--steps"));
        else if (a == "--shift-v") c.shift_v = std::stod(need(i, "--shift-v"));
        else if (a == "--shift-a") c.shift_a = std::stod(need(i, "--shift-a"));
        else if (a == "--vel-sign") c.vel_sign = std::stod(need(i, "--vel-sign"));
        else if (a == "--seed") c.seed = std::stoll(need(i, "--seed"));
        else if (a == "--single-die") c.single_die = true;
        else if (a == "--no-cache") c.no_cache = true;
        else if (a == "--serial-encode") c.serial_encode = true;
        else if (a == "--serial-decode") c.serial_decode = true;
        else if (a == "--use-dit-sampler") c.use_dit_sampler = true;
        else throw std::runtime_error("Unknown argument: " + a);
    }
    if (c.width <= 0 || c.height <= 0 || c.width > 2048 || c.height > 2048 ||
        (c.width % 32) != 0 || (c.height % 32) != 0)
        throw std::runtime_error("width and height must be positive multiples of 32 (<= 2048)");
    if (c.frames < 5 || c.frames > 600)
        throw std::runtime_error("frames must be in [5, 600]");
    if (c.steps < 1 || c.steps > 100)
        throw std::runtime_error("steps must be in [1, 100]");
    if (!std::isfinite(c.shift_v) || c.shift_v <= 0.0 || !std::isfinite(c.shift_a) || c.shift_a <= 0.0)
        throw std::runtime_error("shift-v and shift-a must be finite positive numbers");
    if (!std::isfinite(c.vel_sign))
        throw std::runtime_error("vel-sign must be finite");
    c.frames = align_frame_count(c.frames);
    if (c.out_mp4.empty()) c.out_mp4 = (fs::path(c.work_dir) / "output.mp4").string();
    return c;
}

// ---- Phase 1: Qwen3-VL-32B (Die 0) || Video VAE Enc (Die 1) -> .h3cond ----
int run_phase1_encode(const CliConfig& cfg) {
    WallTimer total_tm;
    fs::create_directories(cfg.work_dir);
    fs::create_directories(cfg.cache_dir);

    InputBundle bundle;
    if (!cfg.inputs_dir.empty()) {
        bundle = load_inputs_dir(cfg.inputs_dir, cfg.width, cfg.height, cfg.ref_image_size);
    } else {
        if (cfg.input_ids_path.empty())
            throw std::runtime_error("Phase 1 requires --inputs-dir or --input-ids");
        bundle.raw_ids = read_bin_vec<int64_t>(cfg.input_ids_path);
        for (const auto& p : cfg.ref_img_paths)
            bundle.images.push_back(load_and_resize_ref_image(p, cfg.width, cfg.height, cfg.ref_image_size));
    }

    // Compute deterministic SHA-256 key over raw_ids + resized ref RGB bytes + weight header fingerprint + ref_image_mode.
    const auto qwen_fp = h3m2::file_header_fingerprint16(cfg.qwen_weights);
    const auto vvae_fp = h3m2::file_header_fingerprint16(cfg.vvae_weights);
    const auto weight_fingerprint = h3m2::combine_weight_fingerprints(qwen_fp, vvae_fp);
    const uint32_t ref_image_mode = (cfg.ref_image_size == "max") ? 1u : 0u;
    const auto key_sha = h3::Qwen3VL::compute_key_sha256(bundle.raw_ids, bundle.images,
                                                         weight_fingerprint, ref_image_mode);
    const std::string sha_hex = h3::Qwen3VL::sha256_hex(key_sha);
    std::string cache_path = cfg.cond_file.empty()
        ? (fs::path(cfg.cache_dir) / (sha_hex + ".h3cond")).string()
        : cfg.cond_file;
    std::string work_cond_ref = (fs::path(cfg.work_dir) / "cond_path.txt").string();

    bool cache_hit = false;
    double t_qwen_s = 0.0, t_vvae_enc_s = 0.0;
    h3::H3CondCache cond;

    if (!cfg.no_cache && fs::exists(cache_path)) {
        if (h3::load_h3cond(cache_path, cond) &&
            cond.weight_fingerprint == weight_fingerprint &&
            cond.ref_image_mode == ref_image_mode) {
            cache_hit = true;
            std::fprintf(stderr, "[phase1] CACHE HIT (%s): text_len=%d, refs=%zu (%.3fs)\n",
                         cache_path.c_str(), cond.text_len, cond.ref_latents.size(), total_tm.elapsed_s());
        } else {
            std::fprintf(stderr, "[phase1] cache file exists but failed validation/fingerprint (%s), recomputing...\n",
                         cache_path.c_str());
        }
    }

    if (!cache_hit) {
        h3::AclEnv env;
        int want_dies = cfg.serial_encode ? 1 : 2;
        if (!env.init(want_dies, 512ULL << 20))
            throw std::runtime_error("Phase 1 AclEnv::init failed: " + env.last_error());

        h3::Qwen3VLOut qwen_out;
        std::vector<h3::H3CondCache::RefLat> ref_lats(bundle.images.size());
        std::exception_ptr err0 = nullptr, err1 = nullptr;

        auto run_qwen = [&]() {
            try {
                WallTimer wt;
                h3::Qwen3VL qwen;
                if (!qwen.load(env, 0, cfg.qwen_weights))
                    throw std::runtime_error("Qwen3VL::load failed: " + qwen.last_error());
                std::fprintf(stderr, "[phase1][die0] Qwen3-VL loaded in %.2fs, encoding %zu raw tokens + %zu images...\n",
                             wt.elapsed_s(), bundle.raw_ids.size(), bundle.images.size());
                double enc_s = 0.0;
                if (!qwen.encode_tokens(env, 0, bundle.raw_ids, bundle.images, qwen_out, &enc_s))
                    throw std::runtime_error("Qwen3VL::encode_tokens failed: " + qwen.last_error());
                qwen.unload();
                t_qwen_s = wt.elapsed_s();
                std::fprintf(stderr, "[phase1][die0] Qwen3-VL done: seq_len=%d (encode=%.2fs, total=%.2fs)\n",
                             qwen_out.seq_len, enc_s, t_qwen_s);
            } catch (...) {
                err0 = std::current_exception();
            }
        };

        auto run_vvae_enc = [&]() {
            try {
                if (bundle.images.empty()) return;
                WallTimer wt;
                int enc_die = cfg.serial_encode ? 0 : 1;
                h3::VideoVae vvae;
                if (!vvae.load(env, enc_die, cfg.vvae_weights, h3::VideoVaeLoadMode::EncoderOnly))
                    throw std::runtime_error("VideoVae::load (enc) failed: " + vvae.last_error());
                for (size_t i = 0; i < bundle.images.size(); ++i) {
                    const auto& im = bundle.images[i];
                    // Convert [H,W,3] RGB [0,1] -> [1,3,1,H,W] FP32 [-1,1]
                    const int64_t H = im.height, W = im.width, HW = H * W;
                    std::vector<float> x_chw(static_cast<size_t>(3 * HW));
                    for (int64_t p = 0; p < HW; ++p) {
                        x_chw[0 * HW + p] = im.rgb[p * 3 + 0] * 2.0f - 1.0f;
                        x_chw[1 * HW + p] = im.rgb[p * 3 + 1] * 2.0f - 1.0f;
                        x_chw[2 * HW + p] = im.rgb[p * 3 + 2] * 2.0f - 1.0f;
                    }
                    h3::VideoVaeEncodeOut eo;
                    double es = 0.0;
                    if (!vvae.encode(env, enc_die, x_chw.data(), 1, 1, H, W, eo, &es))
                        throw std::runtime_error("VideoVae::encode failed on ref " + std::to_string(i) + ": " + vvae.last_error());
                    h3::H3CondCache::RefLat rl;
                    rl.t = static_cast<int32_t>(eo.T);
                    rl.h = static_cast<int32_t>(eo.H);
                    rl.w = static_cast<int32_t>(eo.W);
                    rl.latent = std::move(eo.latents);
                    auto st = check_stats(rl.latent);
                    std::fprintf(stderr, "[phase1][die%d] ref[%zu] %ldx%ld -> latent [24,%d,%d,%d] (%.2fs, rms=%.4f, nan=%zu)\n",
                                 enc_die, i, H, W, rl.t, rl.h, rl.w, es, st.rms, st.n_nan);
                    if (st.n_nan > 0 || st.n_inf > 0)
                        throw std::runtime_error("NaN/Inf in ref image latent " + std::to_string(i));
                    ref_lats[i] = std::move(rl);
                }
                vvae.unload();
                t_vvae_enc_s = wt.elapsed_s();
                std::fprintf(stderr, "[phase1][die%d] Video VAE Encode all %zu refs done in %.2fs\n",
                             enc_die, bundle.images.size(), t_vvae_enc_s);
            } catch (...) {
                err1 = std::current_exception();
            }
        };

        if (cfg.serial_encode) {
            run_qwen();
            if (err0) std::rethrow_exception(err0);
            run_vvae_enc();
            if (err1) std::rethrow_exception(err1);
        } else {
            std::thread th0(run_qwen);
            std::thread th1(run_vvae_enc);
            th0.join();
            th1.join();
            if (err0) std::rethrow_exception(err0);
            if (err1) std::rethrow_exception(err1);
        }

        auto qst = check_stats(qwen_out.text_embeds);
        std::fprintf(stderr, "[phase1] text_embeds stats: n=%zu, min=%.4f, max=%.4f, rms=%.4f, nan=%zu, inf=%zu\n",
                     qst.n, qst.min_v, qst.max_v, qst.rms, qst.n_nan, qst.n_inf);
        if (qst.n_nan > 0 || qst.n_inf > 0)
            throw std::runtime_error("NaN/Inf in Qwen3-VL text_embeds");

        cond.text_len = qwen_out.seq_len;
        cond.text_embeds = std::move(qwen_out.text_embeds);
        cond.token_tags = std::move(qwen_out.token_tags);
        cond.ref_latents = std::move(ref_lats);
        cond.sha256 = key_sha;
        cond.weight_fingerprint = weight_fingerprint;
        cond.ref_image_mode = ref_image_mode;

        if (!h3::save_h3cond(cache_path, cond))
            throw std::runtime_error("save_h3cond failed: " + cache_path);
        std::fprintf(stderr, "[phase1] saved .h3cond cache: %s\n", cache_path.c_str());
    }

    {
        std::ofstream pf(work_cond_ref);
        pf << cache_path << "\n";
    }
    {
        std::ofstream tf(fs::path(cfg.work_dir) / "phase1_timing.json");
        tf << "{\n"
           << "  \"cache_hit\": " << (cache_hit ? "true" : "false") << ",\n"
           << "  \"cond_path\": \"" << json_escape(cache_path) << "\",\n"
           << "  \"sha256\": \"" << json_escape(sha_hex) << "\",\n"
           << "  \"text_len\": " << cond.text_len << ",\n"
           << "  \"num_refs\": " << cond.ref_latents.size() << ",\n"
           << "  \"qwen3vl_s\": " << std::fixed << std::setprecision(3) << t_qwen_s << ",\n"
           << "  \"video_vae_enc_s\": " << t_vvae_enc_s << ",\n"
           << "  \"phase1_total_s\": " << total_tm.elapsed_s() << "\n"
           << "}\n";
    }
    return 0;
}

// ---- Phase 2: 2-Die SP-2 Turbo DiT 8-Step Denoising ----
int run_phase2_denoise(const CliConfig& cfg) {
    WallTimer total_tm;
    fs::create_directories(cfg.work_dir);

    std::string cond_path = cfg.cond_file;
    if (cond_path.empty()) {
        std::string ref_file = (fs::path(cfg.work_dir) / "cond_path.txt").string();
        if (!fs::exists(ref_file))
            throw std::runtime_error("Phase 2 needs --cond-file or <work-dir>/cond_path.txt from Phase 1");
        std::ifstream f(ref_file);
        std::getline(f, cond_path);
        while (!cond_path.empty() && (cond_path.back() == '\r' || cond_path.back() == '\n')) cond_path.pop_back();
    }

    h3::H3CondCache cond;
    if (!h3::load_h3cond(cond_path, cond))
        throw std::runtime_error("Phase 2 load_h3cond failed: " + cond_path);

    const int32_t T = video_latent_t(cfg.frames);
    const int32_t Hh = cfg.height / 16;
    const int32_t Ww = cfg.width / 16;
    const int32_t AT = audio_latent_t(cfg.frames);

    std::vector<h3::RefBlock> refs;
    refs.reserve(cond.ref_latents.size());
    for (const auto& r : cond.ref_latents) {
        h3::RefBlock rb;
        rb.kind = h3::RefKind::kImage;
        rb.latent_t = r.t;
        rb.latent_h = r.h;
        rb.latent_w = r.w;
        rb.video_latent = r.latent;
        refs.push_back(std::move(rb));
    }

    h3::PackedLayout preview = h3::PackedLayout::build(cond.text_len, T, Hh, Ww, AT, refs);
    std::fprintf(stderr,
        "[phase2] target %dx%d %df (latent_t=%d, latent_hw=%dx%d, audio_t=%d) | text_len=%d, refs=%zu -> packed seq_len=%d\n",
        cfg.width, cfg.height, cfg.frames, T, Hh, Ww, AT, cond.text_len, refs.size(), preview.seq_len);

    // Deterministic Gaussian initial noise
    std::mt19937_64 rng(static_cast<uint64_t>(cfg.seed));
    std::normal_distribution<float> norm(0.0f, 1.0f);
    std::vector<float> x_video(static_cast<size_t>(h3::kVideoCh) * T * Hh * Ww);
    std::vector<float> x_audio(static_cast<size_t>(h3::kAudioCh) * 2 * AT);
    for (float& v : x_video) v = norm(rng);
    for (float& v : x_audio) v = norm(rng);

    WallTimer load_tm;
    h3::H3DiTEngine dit;
    dit.init(cfg.dit_weights, !cfg.single_die);
    bool lora_loaded = false;
    if (!cfg.no_lora && !cfg.lora_path.empty()) {
        WallTimer lt;
        dit.load_lora(cfg.lora_path);
        lora_loaded = true;
        std::fprintf(stderr, "[phase2] loaded online Turbo LoRA %s (%.1f MiB/die) in %.2fs\n",
                     cfg.lora_path.c_str(), static_cast<double>(dit.lora_bytes_per_die()) / (1024.0 * 1024.0),
                     lt.elapsed_s());
    }
    double dit_load_s = load_tm.elapsed_s();
    std::fprintf(stderr, "[phase2] H3DiTEngine initialized (sp2=%d, lora=%d) in %.2fs\n",
                 !cfg.single_die ? 1 : 0, lora_loaded ? 1 : 0, dit_load_s);

    std::vector<double> step_ms;
    WallTimer denoise_tm;
    int32_t taylor_mode = 0;
    if (const char* tv = std::getenv("H3_TAYLOR_MODE"); tv && *tv) {
        taylor_mode = std::atoi(tv);
    }
    bool route_dit_sampler = cfg.use_dit_sampler;
    if (taylor_mode > 0 && !route_dit_sampler) {
        if (std::abs(cfg.vel_sign - 1.0) < 1e-6) {
            route_dit_sampler = true;
            std::fprintf(stderr,
                         "[phase2] H3_TAYLOR_MODE=%d detected: auto-enabling H3DiTEngine::sample_euler\n",
                         taylor_mode);
        } else {
            std::fprintf(stderr,
                         "[phase2] WARNING: H3_TAYLOR_MODE=%d ignored because --vel-sign=%.3f != +1.0\n",
                         taylor_mode, cfg.vel_sign);
        }
    }
    if (route_dit_sampler && std::abs(cfg.vel_sign - 1.0) < 1e-6) {
        h3::SampleConfig scfg;
        scfg.steps = cfg.steps;
        scfg.shift_v = cfg.shift_v;
        scfg.shift_a = cfg.shift_a;
        scfg.seed = cfg.seed;
        std::fprintf(stderr,
                     "[phase2] running H3DiTEngine::sample_euler (steps=%d, shift_v=%.2f, shift_a=%.2f, seed=%lld, taylor=%d)...\n",
                     scfg.steps, scfg.shift_v, scfg.shift_a, (long long)scfg.seed, taylor_mode);
        step_ms = dit.sample_euler(x_video, x_audio, cond.text_embeds, cond.token_tags,
                                   refs, T, Hh, Ww, AT, scfg);
    } else {
        auto make_grid = [](int32_t n, double shift) {
            std::vector<double> g;
            g.reserve(static_cast<size_t>(n + 1));
            for (int32_t k = n; k >= 0; --k)
                g.push_back(h3::time_shift_sigma(static_cast<double>(k) / n, 1.0, shift));
            return g;
        };
        auto gv = make_grid(cfg.steps, cfg.shift_v);
        auto ga = make_grid(cfg.steps, cfg.shift_a);

        WallTimer ref_tm;
        std::vector<float> refined_text = dit.run_token_refiner(cond.text_embeds, cond.text_len);
        std::fprintf(stderr, "[phase2] run_token_refiner(L=%d) done in %.1fms (cached across %d steps)\n",
                     cond.text_len, ref_tm.elapsed_s() * 1000.0, cfg.steps);

        for (int32_t i = 0; i < cfg.steps; ++i) {
            h3::DitInput in;
            in.x_latent = x_video;
            in.audio_latent = x_audio;
            in.text_embeds = refined_text;
            in.text_embeds_refined = true;
            in.token_tags = cond.token_tags;
            in.refs = refs;
            in.latent_t = T;
            in.latent_h = Hh;
            in.latent_w = Ww;
            in.audio_t = AT;
            in.sigma = static_cast<float>(gv[i]);
            in.shift_v = cfg.shift_v;
            in.shift_a = cfg.shift_a;
            in.seed = cfg.seed;

            WallTimer st_tm;
            h3::DitOutput out = dit.forward_step(in);
            double ms = st_tm.elapsed_s() * 1000.0;
            step_ms.push_back(ms);

            const double dv = (gv[i + 1] - gv[i]) * cfg.vel_sign;
            const double da = (ga[i + 1] - ga[i]) * cfg.vel_sign;
            for (size_t k = 0; k < x_video.size(); ++k)
                x_video[k] += static_cast<float>(dv * out.v_video[k]);
            for (size_t k = 0; k < x_audio.size(); ++k)
                x_audio[k] += static_cast<float>(da * out.v_audio[k]);

            auto vst = check_stats(x_video);
            auto ast = check_stats(x_audio);
            std::fprintf(stderr,
                "[phase2] step %d/%d sigma_v=%.4f->%.4f sigma_a=%.4f->%.4f %.1fms | x_v rms=%.4f (nan=%zu) | x_a rms=%.4f (nan=%zu)\n",
                i + 1, cfg.steps, gv[i], gv[i+1], ga[i], ga[i+1], ms, vst.rms, vst.n_nan, ast.rms, ast.n_nan);
            if (vst.n_nan > 0 || vst.n_inf > 0 || ast.n_nan > 0 || ast.n_inf > 0)
                throw std::runtime_error("NaN/Inf detected during DiT denoising at step " + std::to_string(i + 1));
        }
    }
    double denoise_s = denoise_tm.elapsed_s();
    dit.unload();

    write_bin_vec((fs::path(cfg.work_dir) / "latents_video.bin").string(), x_video);
    write_bin_vec((fs::path(cfg.work_dir) / "latents_audio.bin").string(), x_audio);

    {
        std::ofstream tf(fs::path(cfg.work_dir) / "phase2_timing.json");
        tf << "{\n"
           << "  \"width\": " << cfg.width << ",\n"
           << "  \"height\": " << cfg.height << ",\n"
           << "  \"frames\": " << cfg.frames << ",\n"
           << "  \"latent_t\": " << T << ",\n"
           << "  \"latent_h\": " << Hh << ",\n"
           << "  \"latent_w\": " << Ww << ",\n"
           << "  \"audio_t\": " << AT << ",\n"
           << "  \"packed_seq_len\": " << preview.seq_len << ",\n"
           << "  \"sp2\": " << (!cfg.single_die ? "true" : "false") << ",\n"
           << "  \"steps\": " << cfg.steps << ",\n"
           << "  \"shift_v\": " << cfg.shift_v << ",\n"
           << "  \"shift_a\": " << cfg.shift_a << ",\n"
           << "  \"seed\": " << cfg.seed << ",\n"
           << "  \"dit_load_s\": " << std::fixed << std::setprecision(3) << dit_load_s << ",\n"
           << "  \"dit_denoise_s\": " << denoise_s << ",\n"
           << "  \"step_ms\": [";
        for (size_t i = 0; i < step_ms.size(); ++i) {
            if (i) tf << ", ";
            tf << std::fixed << std::setprecision(1) << step_ms[i];
        }
        tf << "],\n"
           << "  \"phase2_total_s\": " << std::fixed << std::setprecision(3) << total_tm.elapsed_s() << "\n"
           << "}\n";
    }
    std::fprintf(stderr, "[phase2] DONE: denoise=%.2fs (total=%.2fs), latents saved to %s\n",
                 denoise_s, total_tm.elapsed_s(), cfg.work_dir.c_str());
    return 0;
}

// ---- Phase 3: Audio VAE Dec + 2-Die Parallel Video VAE Dec -> streaming ffmpeg MP4 ----
int run_phase3_decode(const CliConfig& cfg) {
    WallTimer total_tm;
    fs::create_directories(cfg.work_dir);
    if (auto parent = fs::path(cfg.out_mp4).parent_path(); !parent.empty())
        fs::create_directories(parent);

    const int32_t T = video_latent_t(cfg.frames);
    const int32_t Hh = cfg.height / 16;
    const int32_t Ww = cfg.width / 16;
    const int32_t AT = audio_latent_t(cfg.frames);

    auto x_video = read_bin_vec<float>((fs::path(cfg.work_dir) / "latents_video.bin").string());
    auto x_audio = read_bin_vec<float>((fs::path(cfg.work_dir) / "latents_audio.bin").string());
    const size_t exp_v = static_cast<size_t>(h3::kVideoCh) * T * Hh * Ww;
    const size_t exp_a = static_cast<size_t>(h3::kAudioCh) * 2 * AT;
    if (x_video.size() != exp_v)
        throw std::runtime_error("latents_video.bin size mismatch: got " + std::to_string(x_video.size()) +
                                 " expected " + std::to_string(exp_v));
    if (x_audio.size() != exp_a)
        throw std::runtime_error("latents_audio.bin size mismatch: got " + std::to_string(x_audio.size()) +
                                 " expected " + std::to_string(exp_a));

    h3::AclEnv env;
    const bool use_2die_vdec = (!cfg.serial_decode && T > 5);
    int want_dies = cfg.serial_decode ? 1 : 2;
    if (!env.init(want_dies, 512ULL << 20))
        throw std::runtime_error("Phase 3 AclEnv::init failed: " + env.last_error());

    h3::VideoVae vvae0, vvae1;
    h3::AudioVaeOutput aout;
    double t_vdec_s = 0.0, t_adec_s = 0.0;
    std::string wav_path = (fs::path(cfg.work_dir) / "audio_32k.wav").string();
    std::exception_ptr err0 = nullptr, err1 = nullptr;

    // Stage 3: Zero-idle 2-Die overlap + streaming RGB24 ffmpeg mux.
    // On 2 dies (when T > 5 -> multiple clip chunks):
    //   - Die 0 loads DecoderOnly VideoVae (~1s) and IMMEDIATELY starts decoding Clip 0.
    //   - Concurrently on Die 1 worker thread (`die1_prepare`): Audio VAE decode + WAV write
    //     -> signal `wav_ready` -> unload Audio VAE -> load DecoderOnly VideoVae -> join dynamic
    //     temporal-chunk work-stealing queue alongside Die 0.
    //   - `ffmpeg` spawns lazily on the first RGB24 chunk once `wav_ready` is satisfied.
    WallTimer vdec_total_tm;
    auto run_adec_and_prep_die1 = [&](std::promise<void>* wav_ready_p) {
        bool wav_signaled = false;
        try {
            WallTimer wt;
            int adie = cfg.serial_decode ? 0 : 1;
            h3::AudioVae avae;
            if (!avae.load(env, adie, cfg.avae_weights))
                throw std::runtime_error("AudioVae::load failed: " + avae.last_error());
            double ds = 0.0;
            if (!avae.decode(env, adie, x_audio.data(), 1, AT, aout, &ds))
                throw std::runtime_error("AudioVae::decode failed: " + avae.last_error());
            avae.unload();
            auto st = check_stats(aout.samples);
            if (st.n_nan > 0 || st.n_inf > 0)
                throw std::runtime_error("NaN/Inf in Audio VAE decoded waveform");
            if (!h3::AudioVae::write_wav_stereo_32k(wav_path, aout.samples.data(), aout.length))
                throw std::runtime_error("write_wav_stereo_32k failed: " + wav_path);
            t_adec_s = wt.elapsed_s();
            std::fprintf(stderr, "[phase3][die%d] Audio VAE Dec + WAV done: [1,2,%ld] @32kHz (decode=%.2fs, total=%.2fs, peak=%.4f, rms=%.4f, nan=%zu)\n",
                         adie, aout.length, ds, t_adec_s, std::max(std::abs(st.min_v), std::abs(st.max_v)), st.rms, st.n_nan);
            if (wav_ready_p) {
                wav_ready_p->set_value();
                wav_signaled = true;
            }
            if (use_2die_vdec) {
                if (!vvae1.load(env, 1, cfg.vvae_weights, h3::VideoVaeLoadMode::DecoderOnly))
                    throw std::runtime_error("VideoVae::load (die1 dec) failed: " + vvae1.last_error());
            }
        } catch (...) {
            auto ep = std::current_exception();
            if (wav_ready_p && !wav_signaled) {
                wav_ready_p->set_exception(ep);
            }
            throw;
        }
    };

    std::promise<void> wav_promise;
    std::shared_future<void> wav_future = wav_promise.get_future().share();
    if (cfg.serial_decode) {
        run_adec_and_prep_die1(&wav_promise);
        if (!vvae0.load(env, 0, cfg.vvae_weights, h3::VideoVaeLoadMode::DecoderOnly))
            throw std::runtime_error("VideoVae::load (die0 dec) failed: " + vvae0.last_error());
    } else if (!use_2die_vdec) {
        std::thread th0([&]() {
            try {
                if (!vvae0.load(env, 0, cfg.vvae_weights, h3::VideoVaeLoadMode::DecoderOnly))
                    throw std::runtime_error("VideoVae::load (die0 dec) failed: " + vvae0.last_error());
            } catch (...) { err0 = std::current_exception(); }
        });
        std::thread th1([&]() {
            try { run_adec_and_prep_die1(&wav_promise); }
            catch (...) { err1 = std::current_exception(); }
        });
        th0.join();
        th1.join();
        if (err0) std::rethrow_exception(err0);
        if (err1) std::rethrow_exception(err1);
    } else {
        // Fast Die 0 DecoderOnly load (~1s); Die 1 Audio VAE + vvae1 load overlaps inside decode_multi_die_stream.
        if (!vvae0.load(env, 0, cfg.vvae_weights, h3::VideoVaeLoadMode::DecoderOnly))
            throw std::runtime_error("VideoVae::load (die0 dec) failed: " + vvae0.last_error());
    }

    // Stream Video VAE RGB24 chunks directly into ffmpeg stdin and mux with WAV -> H.264 + AAC MP4.
    const int64_t H = static_cast<int64_t>(Hh) * 16;
    const int64_t W = static_cast<int64_t>(Ww) * 16;
    SubprocessPipe sp;
    bool sp_started = false;
    auto ensure_ffmpeg_started = [&]() {
        if (sp_started) return;
        wav_future.get(); // ensure WAV file is flushed on disk before ffmpeg opens it
        sp = SubprocessPipe::spawn({
            "ffmpeg", "-y", "-v", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", std::to_string(W) + "x" + std::to_string(H),
            "-r", "24", "-i", "-",
            "-i", normalize_ffmpeg_path(wav_path),
            "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ar", "32000", "-ac", "2",
            "-shortest", "-movflags", "+faststart",
            normalize_ffmpeg_path(cfg.out_mp4)
        }, /*write_stdin=*/true);
        sp_started = true;
    };

    int64_t F = 0;
    double mux_s = 0.0;
    bool pipe_failed = false;
    auto stream_cb = [&](const uint8_t* rgb24, int64_t num_frames, int64_t ch_h, int64_t ch_w) -> bool {
        if (ch_h != H || ch_w != W) {
            pipe_failed = true;
            return false;
        }
        ensure_ffmpeg_started();
        const size_t nbytes = static_cast<size_t>(num_frames) * static_cast<size_t>(H) *
                              static_cast<size_t>(W) * 3u;
        WallTimer wt;
        const bool ok = (std::fwrite(rgb24, 1, nbytes, sp.stream) == nbytes);
        mux_s += wt.elapsed_s();
        if (!ok) {
            pipe_failed = true;
            return false;
        }
        F += num_frames;
        return true;
    };

    double ds = 0.0;
    int64_t decoded_frames = 0;
    std::string multi_err;
    bool dec_ok = false;
    if (use_2die_vdec) {
        dec_ok = h3::VideoVae::decode_multi_die_stream(
            env, vvae0, vvae1, x_video.data(), 1, T, Hh, Ww, stream_cb, &decoded_frames, &multi_err, &ds,
            [&]() { run_adec_and_prep_die1(&wav_promise); });
    } else {
        dec_ok = vvae0.decode_stream(env, 0, x_video.data(), 1, T, Hh, Ww, stream_cb, &decoded_frames, &ds);
    }
    vvae0.unload();
    if (use_2die_vdec) vvae1.unload();
    t_vdec_s = vdec_total_tm.elapsed_s();

    int rc = 0;
    if (sp_started) {
        WallTimer flush_tm;
        rc = sp.close_and_wait();
        mux_s += flush_tm.elapsed_s();
    }

    if (!dec_ok) {
        std::string err = pipe_failed ? "fwrite to ffmpeg pipe failed during Video VAE streaming"
                                      : ("VideoVae decode failed: " +
                                         (!multi_err.empty() ? multi_err : vvae0.last_error()));
        throw std::runtime_error(err);
    }
    if (rc != 0) throw std::runtime_error("ffmpeg mux exited with status " + std::to_string(rc));

    std::fprintf(stderr, "[phase3][%s] Video VAE Dec (stream) done: [1,3,%ld,%ld,%ld] (decode=%.2fs, total=%.2fs, mux=%.2fs)\n",
                 use_2die_vdec ? "2die" : "die0", F, H, W, ds, t_vdec_s, mux_s);

    {
        std::ofstream tf(fs::path(cfg.work_dir) / "phase3_timing.json");
        tf << "{\n"
           << "  \"out_mp4\": \"" << json_escape(cfg.out_mp4) << "\",\n"
           << "  \"wav_path\": \"" << json_escape(wav_path) << "\",\n"
           << "  \"decoded_frames\": " << F << ",\n"
           << "  \"decoded_width\": " << W << ",\n"
           << "  \"decoded_height\": " << H << ",\n"
           << "  \"audio_samples_32k\": " << aout.length << ",\n"
           << "  \"video_vae_dec_s\": " << std::fixed << std::setprecision(3) << t_vdec_s << ",\n"
           << "  \"audio_vae_dec_s\": " << t_adec_s << ",\n"
           << "  \"ffmpeg_mux_s\": " << mux_s << ",\n"
           << "  \"phase3_total_s\": " << total_tm.elapsed_s() << "\n"
           << "}\n";
    }
    std::fprintf(stderr, "[phase3] DONE: wrote %s (%ldx%ld %ldf + 32kHz stereo, mux=%.2fs, total=%.2fs)\n",
                 cfg.out_mp4.c_str(), W, H, F, mux_s, total_tm.elapsed_s());
    return 0;
}

// ---- Isolated child phase launcher for --phase all ----
int spawn_self_phase(const char* self_exe, int argc, char** argv, const std::string& phase) {
    std::vector<std::string> args_storage;
    args_storage.push_back(self_exe);
    bool replaced = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--phase" && i + 1 < argc) {
            args_storage.push_back("--phase");
            args_storage.push_back(phase);
            ++i;
            replaced = true;
        } else {
            args_storage.push_back(a);
        }
    }
    if (!replaced) {
        args_storage.push_back("--phase");
        args_storage.push_back(phase);
    }
    std::vector<char*> cargs;
    for (auto& s : args_storage) cargs.push_back(s.data());
    cargs.push_back(nullptr);

    pid_t pid = fork();
    if (pid < 0) throw std::runtime_error("fork() failed for phase " + phase);
    if (pid == 0) {
        execv(self_exe, cargs.data());
        std::perror("execv");
        _exit(127);
    }
    int status = 0;
    if (waitpid(pid, &status, 0) < 0) throw std::runtime_error("waitpid() failed for phase " + phase);
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        throw std::runtime_error("Sub-phase '" + phase + "' failed with exit status " +
                                 std::to_string(WIFEXITED(status) ? WEXITSTATUS(status) : -1));
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        CliConfig cfg = parse_args(argc, argv);
        if (cfg.phase == "encode")  return run_phase1_encode(cfg);
        if (cfg.phase == "denoise") return run_phase2_denoise(cfg);
        if (cfg.phase == "decode")  return run_phase3_decode(cfg);
        if (cfg.phase == "all") {
            WallTimer e2e_tm;
            std::string self_exe = fs::read_symlink("/proc/self/exe").string();
            std::fprintf(stderr, "=== [H3 Ref2VA E2E] Starting Phase 1 (Encode + .h3cond Cache) ===\n");
            spawn_self_phase(self_exe.c_str(), argc, argv, "encode");
            std::fprintf(stderr, "=== [H3 Ref2VA E2E] Starting Phase 2 (DiT SP-2 Turbo Denoise) ===\n");
            spawn_self_phase(self_exe.c_str(), argc, argv, "denoise");
            std::fprintf(stderr, "=== [H3 Ref2VA E2E] Starting Phase 3 (Parallel Video+Audio VAE Decode + Mux) ===\n");
            spawn_self_phase(self_exe.c_str(), argc, argv, "decode");

            double total_s = e2e_tm.elapsed_s();
            std::ofstream tf(fs::path(cfg.work_dir) / "timing.json");
            tf << "{\n"
               << "  \"out_mp4\": \"" << json_escape(cfg.out_mp4) << "\",\n"
               << "  \"e2e_total_s\": " << std::fixed << std::setprecision(3) << total_s << ",\n"
               << "  \"phase1\": " << read_text_file((fs::path(cfg.work_dir) / "phase1_timing.json").string()) << ",\n"
               << "  \"phase2\": " << read_text_file((fs::path(cfg.work_dir) / "phase2_timing.json").string()) << ",\n"
               << "  \"phase3\": " << read_text_file((fs::path(cfg.work_dir) / "phase3_timing.json").string()) << "\n"
               << "}\n";
            std::fprintf(stderr, "=== [H3 Ref2VA E2E] ALL PHASES COMPLETE in %.2fs -> %s ===\n",
                         total_s, cfg.out_mp4.c_str());
            return 0;
        }
        throw std::runtime_error("Invalid --phase: " + cfg.phase);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[ERROR] %s\n", e.what());
        return 1;
    }
}

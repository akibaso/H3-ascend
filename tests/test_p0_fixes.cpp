// Sprint 0 P0/P1 Unit, Concurrency & Security Regression Tests (CPU-only, zero NPU init).
// Covers H1 (OpCacheKey scale_bits), H2 (OpCache LRU & thread safety),
// H3 (Qwen3VL::compute_key_sha256 full int64_t tail sensitivity),
// H4 (h3_crc32 IEEE + 8-thread race + WeightLoader CWE-190/CWE-125/shape validation),
// H5/H9 (H3CondCache atomic save, round-trip, tamper & forged-header OOM DoS rejection).

#include "csrc/models/h3_qwen3vl.h"
#include "csrc/runtime/op_cache.h"
#include "csrc/runtime/weight_loader.h"

#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <sys/resource.h>
#include <sys/wait.h>
#include <thread>
#include <type_traits>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;

namespace {

int g_pass = 0;
int g_fail = 0;

void record(const char* id, const char* desc, bool ok, const std::string& detail = "") {
    if (ok) {
        ++g_pass;
        std::printf("[PASS] %s: %s%s%s\n", id, desc, detail.empty() ? "" : " | ", detail.c_str());
    } else {
        ++g_fail;
        std::printf("[FAIL] %s: %s%s%s\n", id, desc, detail.empty() ? "" : " | ", detail.c_str());
    }
    std::fflush(stdout);
}

// Run a test body inside a forked child with an optional virtual address-space cap (bytes)
// so a CWE-190 SIGSEGV or forged-header OOM in pre-fix code fails the case cleanly instead
// of terminating the whole test runner.
bool run_isolated(const std::function<bool()>& fn, uint64_t rlimit_as_bytes, std::string& diag) {
    std::fflush(stdout);
    std::fflush(stderr);
    pid_t pid = ::fork();
    if (pid < 0) {
        diag = "fork() failed";
        return false;
    }
    if (pid == 0) {
        if (rlimit_as_bytes > 0) {
            struct rlimit rl{};
            rl.rlim_cur = rlimit_as_bytes;
            rl.rlim_max = rlimit_as_bytes;
            ::setrlimit(RLIMIT_AS, &rl);
        }
        bool ok = false;
        try {
            ok = fn();
        } catch (const std::bad_alloc&) {
            ::_exit(42);
        } catch (...) {
            ::_exit(43);
        }
        ::_exit(ok ? 0 : 1);
    }
    int status = 0;
    if (::waitpid(pid, &status, 0) < 0) {
        diag = "waitpid() failed";
        return false;
    }
    if (WIFEXITED(status)) {
        int code = WEXITSTATUS(status);
        if (code == 0) return true;
        if (code == 42) diag = "std::bad_alloc (unbounded allocation / OOM)";
        else if (code == 43) diag = "unexpected C++ exception";
        else diag = "assertion returned false (exit=" + std::to_string(code) + ")";
        return false;
    }
    if (WIFSIGNALED(status)) {
        diag = "crashed with signal " + std::to_string(WTERMSIG(status));
        return false;
    }
    diag = "unknown child termination";
    return false;
}

uint32_t float_to_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

// SFINAE detection for H1 (OpCacheKey::scale_bits) and H2 (OpCache::set_evict_sync)
template <typename T, typename = void>
struct has_scale_bits : std::false_type {};
template <typename T>
struct has_scale_bits<T, std::void_t<decltype(std::declval<T&>().scale_bits)>> : std::true_type {};

template <typename T, typename = void>
struct has_scale_field : std::false_type {};
template <typename T>
struct has_scale_field<T, std::void_t<decltype(std::declval<T&>().scale)>> : std::true_type {};

template <typename T, typename = void>
struct has_evict_sync : std::false_type {};
template <typename T>
struct has_evict_sync<T, std::void_t<decltype(std::declval<T&>().set_evict_sync(std::declval<std::function<void(int32_t)>>()))>>
    : std::true_type {};

// ---- Test H1: OpCacheKey scale_bits discrimination ----
template <typename Key = h3::OpCacheKey>
void test_h1_op_cache_key_scale() {
    if constexpr (has_scale_bits<Key>::value) {
        Key k1{};
        k1.die_id = 0;
        k1.kind = static_cast<uint32_t>(h3::OpKind::PFA_V3_BNSD);
        k1.flags = 0;
        k1.d0 = 1; k1.d1 = 16; k1.d2 = 1024; k1.d3 = 128;
        k1.scale_bits = float_to_bits(1.0f / std::sqrt(128.0f));

        Key k2 = k1;
        k2.scale_bits = float_to_bits(1.0f / std::sqrt(72.0f));

        Key k3 = k1;
        k3.scale_bits = float_to_bits(1.0f);

        h3::OpCacheKeyHash hasher;
        bool neq = !(k1 == k2) && !(k1 == k3) && !(k2 == k3);
        bool hash_diff = (hasher(k1) != hasher(k2)) || (hasher(k1) != hasher(k3));

        h3::OpCache cache(16);
        auto e1 = std::make_shared<h3::OpCacheEntry>();
        e1->workspace_size = 111;
        auto e2 = std::make_shared<h3::OpCacheEntry>();
        e2->workspace_size = 222;
        cache.put(k1, e1);
        cache.put(k2, e2);

        auto g1 = cache.get(k1);
        auto g2 = cache.get(k2);
        auto g3 = cache.get(k3);
        bool lookup_ok = (g1 && g1->workspace_size == 111) &&
                         (g2 && g2->workspace_size == 222) &&
                         (!g3) && (cache.size() == 2);

        record("H1", "OpCacheKey scale_bits differentiates identical shapes with distinct scales",
               neq && hash_diff && lookup_ok,
               lookup_ok ? "distinct keys & cache entries verified" : "collision detected");
    } else {
        record("H1", "OpCacheKey includes scale_bits field", false,
               "OpCacheKey missing scale_bits — identical shapes with different attention scales silently collide");
    }
}

// ---- Test H2: OpCache LRU eviction, MRU promotion & concurrent access ----
template <typename Cache = h3::OpCache>
void test_h2_op_cache_lru_and_concurrency() {
    h3::OpCache cache(2);
    h3::OpCacheKey k1{0, 1, 0, 10, 20, 30, 40};
    h3::OpCacheKey k2{0, 1, 0, 11, 20, 30, 40};
    h3::OpCacheKey k3{0, 1, 0, 12, 20, 30, 40};

    auto e1 = std::make_shared<h3::OpCacheEntry>(); e1->workspace_size = 1;
    auto e2 = std::make_shared<h3::OpCacheEntry>(); e2->workspace_size = 2;
    auto e3 = std::make_shared<h3::OpCacheEntry>(); e3->workspace_size = 3;

    cache.put(k1, e1);
    cache.put(k2, e2);
    // Touch k1 -> promotes k1 to MRU, so k2 becomes LRU.
    auto g1 = cache.get(k1);
    // Insert k3 -> must evict k2 (not k1).
    cache.put(k3, e3);
    bool lru_ok = (cache.size() == 2) && (g1 != nullptr) &&
                  (cache.get(k1) != nullptr) &&
                  (cache.get(k2) == nullptr) &&
                  (cache.get(k3) != nullptr);
    record("H2a", "OpCache LRU promotion & eviction order", lru_ok);

    // Concurrent multi-thread put/get/clear stress (null executors, CPU-only).
    h3::OpCache mt_cache(32);
    std::atomic<bool> ok{true};
    std::vector<std::thread> threads;
    for (int t = 0; t < 4; ++t) {
        threads.emplace_back([&, t]() {
            for (int i = 0; i < 400; ++i) {
                h3::OpCacheKey k{};
                k.die_id = t % 2;
                k.kind = 1;
                k.d0 = (t * 17 + i) % 64;
                auto e = std::make_shared<h3::OpCacheEntry>();
                e->workspace_size = static_cast<uint64_t>(k.d0);
                mt_cache.put(k, e);
                auto got = mt_cache.get(k);
                if (got && got->workspace_size != static_cast<uint64_t>(k.d0)) {
                    ok.store(false);
                }
            }
        });
    }
    for (auto& th : threads) th.join();
    mt_cache.clear();
    record("H2b", "OpCache 4-thread concurrent put/get/clear stability", ok.load() && mt_cache.size() == 0);

    // H2c: Verify evict_sync callback fires STRICTLY BEFORE evicted entry destruction (prevents async stream UAF).
    if constexpr (has_evict_sync<Cache>::value) {
        std::vector<std::string> events;
        Cache scache(1);
        scache.set_evict_sync([&](int32_t die_id) {
            events.push_back("sync_die_" + std::to_string(die_id));
        });
        h3::OpCacheKey sk1{}; sk1.die_id = 1; sk1.kind = 1; sk1.d0 = 100;
        h3::OpCacheKey sk2{}; sk2.die_id = 0; sk2.kind = 1; sk2.d0 = 200;
        std::shared_ptr<h3::OpCacheEntry> se1(new h3::OpCacheEntry(), [&](h3::OpCacheEntry* p) {
            events.push_back("destroy_se1");
            delete p;
        });
        scache.put(sk1, std::move(se1));
        scache.put(sk2, std::make_shared<h3::OpCacheEntry>()); // evicts sk1 (die 1)
        bool order_ok = (events.size() >= 2 && events[0] == "sync_die_1" && events[1] == "destroy_se1");
        record("H2c", "OpCache invokes evict_sync(die_id) STRICTLY BEFORE destroying evicted entry",
               order_ok,
               order_ok ? "sync_die_1 -> destroy_se1 verified" : "wrong sync/destroy order!");
    } else {
        record("H2c", "OpCache provides set_evict_sync stream-sync hook", false,
               "OpCache missing set_evict_sync — LRU eviction can UAF active async stream");
    }
}

// ---- Test H3: Qwen3VL::compute_key_sha256 full int64_t tail sensitivity ----
void test_h3_qwen3vl_sha256_tail_half() {
    std::vector<int64_t> ids_a(100, 42);
    std::vector<int64_t> ids_b = ids_a;
    // Flip ONLY the last token (index 99 — completely skipped if hashed with sizeof(int32_t)!).
    ids_b[99] = 43;

    // Also test flipping ONLY the upper 32 bits of token 0.
    std::vector<int64_t> ids_c = ids_a;
    ids_c[0] = (1LL << 33) | 42LL;

    std::vector<h3::Qwen3VLImage> no_imgs;
    auto ha1 = h3::Qwen3VL::compute_key_sha256(ids_a, no_imgs);
    auto ha2 = h3::Qwen3VL::compute_key_sha256(ids_a, no_imgs);
    auto hb  = h3::Qwen3VL::compute_key_sha256(ids_b, no_imgs);
    auto hc  = h3::Qwen3VL::compute_key_sha256(ids_c, no_imgs);

    bool det_ok = (ha1 == ha2);
    bool tail_ok = (ha1 != hb);
    bool hi32_ok = (ha1 != hc);

    // Image 1-pixel sensitivity
    h3::Qwen3VLImage im1; im1.height = 2; im1.width = 2; im1.rgb.assign(12, 0.25f);
    h3::Qwen3VLImage im2 = im1; im2.rgb[11] = 0.26f;
    auto hi1 = h3::Qwen3VL::compute_key_sha256(ids_a, {im1});
    auto hi2 = h3::Qwen3VL::compute_key_sha256(ids_a, {im2});
    bool img_ok = (hi1 != hi2) && (hi1 != ha1);

    record("H3", "Qwen3VL::compute_key_sha256 hashes all int64_t bytes (tail index 99, hi32, pixels)",
           det_ok && tail_ok && hi32_ok && img_ok,
           tail_ok ? "tail-half & hi32 collisions impossible" : "COLLISION on tail half of token_ids!");
}

// Helper to write a synthetic H3BIN001 file with optional header/desc overrides.
struct SynthBinOpts {
    bool bad_magic = false;
    bool bad_header_crc = false;
    bool bad_index_crc = false;
    bool bad_payload_crc = false;
    bool overflow_index_range = false;
    bool overflow_data_range = false;
    bool non_nul_name_128 = false;
    bool bad_ndim = false;
    bool negative_shape = false;
    bool shape_bytes_mismatch = false;
    bool truncate_file = false;
};

std::string write_synthetic_h3bin(const fs::path& p, const SynthBinOpts& opt) {
    const std::vector<float> payload = {1.0f, -2.5f, 3.25f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f,
                                        9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f, 16.0f}; // 64 bytes
    const uint64_t data_off = 320; // 64B header + 200B desc + 56B pad = 320 (64B aligned)
    const uint64_t total_sz = data_off + payload.size() * sizeof(float);

    std::vector<uint8_t> buf(total_sz, 0);

    // Payload
    std::memcpy(buf.data() + data_off, payload.data(), payload.size() * sizeof(float));
    uint32_t pcrc = h3::h3_crc32(buf.data() + data_off, payload.size() * sizeof(float));
    if (opt.bad_payload_crc) pcrc ^= 0x1U;

    // Tensor descriptor
    h3::H3BinTensorDesc desc{};
    if (opt.non_nul_name_128) {
        std::memset(desc.name, 'A', sizeof(desc.name)); // NO NUL terminator!
    } else {
        std::snprintf(desc.name, sizeof(desc.name), "blk.0.test.weight");
    }
    desc.dtype = static_cast<uint32_t>(h3::H3DType::F32);
    desc.format = static_cast<uint32_t>(h3::H3Format::ND);
    desc.ndim = opt.bad_ndim ? 99U : 2U;
    desc.shape[0] = opt.negative_shape ? -4 : 4;
    desc.shape[1] = 4;
    desc.shape[2] = 0;
    desc.shape[3] = 0;
    if (opt.overflow_data_range) {
        // UINT64_MAX - 31 + 64 wraps around to 32 <= total_sz!
        desc.data_offset = std::numeric_limits<uint64_t>::max() - 31ULL;
        desc.data_bytes = 64ULL;
    } else if (opt.shape_bytes_mismatch) {
        desc.data_offset = data_off;
        desc.data_bytes = 16ULL; // shape is 4x4 F32 = 64B, but data_bytes claims 16B
        pcrc = h3::h3_crc32(buf.data() + data_off, 16ULL);
    } else {
        desc.data_offset = data_off;
        desc.data_bytes = payload.size() * sizeof(float);
    }
    desc.data_crc32 = pcrc;
    std::memcpy(buf.data() + 64, &desc, sizeof(desc));

    uint32_t icrc = h3::h3_crc32(buf.data() + 64, sizeof(desc));
    if (opt.bad_index_crc) icrc ^= 0x1U;

    // Header
    h3::H3BinHeader hdr{};
    std::memcpy(hdr.magic, opt.bad_magic ? "BADMAGIC" : "H3BIN001", 8);
    hdr.version = 1;
    hdr.num_tensors = 1;
    hdr.index_offset = opt.overflow_index_range ? (std::numeric_limits<uint64_t>::max() - 15ULL) : 64ULL;
    hdr.index_bytes = sizeof(desc);
    hdr.data_offset = data_off;
    hdr.total_file_size = total_sz;
    hdr.index_crc32 = icrc;
    std::memcpy(buf.data(), &hdr, sizeof(hdr));
    uint32_t hcrc = h3::h3_crc32(buf.data(), 48);
    if (opt.bad_header_crc) hcrc ^= 0x1U;
    hdr.header_crc32 = hcrc;
    std::memcpy(buf.data(), &hdr, sizeof(hdr));

    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    size_t write_sz = opt.truncate_file ? 32 : buf.size();
    f.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(write_sz));
    return p.string();
}

// ---- Test H4: h3_crc32 IEEE + 8-thread stress + WeightLoader security bounds ----
void test_h4_crc32_and_weight_loader(const fs::path& tmpdir) {
    // 4a. IEEE 802.3 CRC32 standard check vector ("123456789" -> 0xCBF43926)
    const char* vec = "123456789";
    uint32_t crc_std = h3::h3_crc32(vec, 9);
    uint32_t crc_empty = h3::h3_crc32(vec, 0);
    record("H4a", "h3_crc32 matches IEEE 802.3 check vector (0xCBF43926)",
           crc_std == 0xCBF43926U && crc_empty == 0U);

    // 4b. Valid synthetic .h3bin + 8-thread concurrent open/CRC32 stress
    std::string valid_path = write_synthetic_h3bin(tmpdir / "valid.h3bin", SynthBinOpts{});
    {
        h3::WeightLoader wl;
        bool open_ok = wl.open(valid_path, /*verify_payloads=*/true);
        const auto* tv = wl.find("blk.0.test.weight");
        bool val_ok = open_ok && tv && tv->data_bytes == 64 &&
                      std::fabs(static_cast<const float*>(tv->data)[1] - (-2.5f)) < 1e-6f;
        record("H4b", "WeightLoader::open valid H3BIN001 + CRC32 round-trip", val_ok, wl.last_error());
    }
    {
        std::atomic<bool> race_ok{true};
        std::vector<std::thread> threads;
        for (int t = 0; t < 8; ++t) {
            threads.emplace_back([&]() {
                for (int i = 0; i < 200; ++i) {
                    if (h3::h3_crc32("123456789", 9) != 0xCBF43926U) race_ok.store(false);
                    h3::WeightLoader wl;
                    if (!wl.open(valid_path, true)) race_ok.store(false);
                }
            });
        }
        for (auto& th : threads) th.join();
        record("H4c", "8-thread concurrent h3_crc32 + WeightLoader::open stress (1600 opens)", race_ok.load());
    }

    // Helper for adversarial reject cases (run isolated so SIGSEGV in pre-fix code is reported as FAIL)
    auto expect_reject = [&](const char* id, const char* desc, const std::string& fn, const SynthBinOpts& opt) {
        std::string path = write_synthetic_h3bin(tmpdir / fn, opt);
        std::string diag;
        bool ok = run_isolated([&]() {
            h3::WeightLoader wl;
            return !wl.open(path, true);
        }, 0, diag);
        record(id, desc, ok, diag);
    };

    expect_reject("H4d", "WeightLoader rejects truncated <64B file", "trunc.h3bin",
                  [] { SynthBinOpts o; o.truncate_file = true; return o; }());
    expect_reject("H4e", "WeightLoader rejects bad magic", "bad_magic.h3bin",
                  [] { SynthBinOpts o; o.bad_magic = true; return o; }());
    expect_reject("H4f", "WeightLoader rejects bad header CRC32", "bad_hcrc.h3bin",
                  [] { SynthBinOpts o; o.bad_header_crc = true; return o; }());
    expect_reject("H4g", "WeightLoader rejects bad index CRC32", "bad_icrc.h3bin",
                  [] { SynthBinOpts o; o.bad_index_crc = true; return o; }());
    expect_reject("H4h", "WeightLoader rejects bad payload CRC32", "bad_pcrc.h3bin",
                  [] { SynthBinOpts o; o.bad_payload_crc = true; return o; }());

    // CWE-190 integer wraparound tests!
    expect_reject("H4i", "WeightLoader rejects CWE-190 uint64 overflow in index_offset+index_bytes",
                  "ovf_index.h3bin",
                  [] { SynthBinOpts o; o.overflow_index_range = true; return o; }());
    expect_reject("H4j", "WeightLoader rejects CWE-190 uint64 overflow in data_offset+data_bytes",
                  "ovf_data.h3bin",
                  [] { SynthBinOpts o; o.overflow_data_range = true; return o; }());

    // CWE-125 non-NUL-terminated 128B desc.name (combined with out-of-bounds error path too!)
    {
        SynthBinOpts o;
        o.non_nul_name_128 = true;
        std::string path = write_synthetic_h3bin(tmpdir / "non_nul_name.h3bin", o);
        std::string diag;
        bool ok = run_isolated([&]() {
            h3::WeightLoader wl;
            if (!wl.open(path, true)) return true; // rejecting non-NUL name is safe
            if (wl.num_tensors() != 1) return false;
            return wl.tensors()[0].name.size() <= 128; // bounded via strnlen is also safe
        }, 0, diag);
        record("H4k", "WeightLoader safely bounds non-NUL-terminated 128B desc.name (CWE-125)", ok, diag);
    }

    // Invalid ndim / negative shape / shape vs data_bytes mismatch
    expect_reject("H4l", "WeightLoader rejects invalid ndim > 4", "bad_ndim.h3bin",
                  [] { SynthBinOpts o; o.bad_ndim = true; return o; }());
    expect_reject("H4m", "WeightLoader rejects negative tensor shape dimension", "neg_shape.h3bin",
                  [] { SynthBinOpts o; o.negative_shape = true; return o; }());
    expect_reject("H4n", "WeightLoader rejects shape vs data_bytes mismatch", "mismatch_bytes.h3bin",
                  [] { SynthBinOpts o; o.shape_bytes_mismatch = true; return o; }());

    // H4o: Default fast open skips full payload CRC (header+index CRC still verified),
    //      while H3_VERIFY_WEIGHTS_CRC=1 enforces full payload CRC even when verify_payloads=false.
    {
        SynthBinOpts o;
        o.bad_payload_crc = true;
        std::string bad_payload_path = write_synthetic_h3bin(tmpdir / "env_bad_payload.h3bin", o);
        std::string diag;
        bool ok = run_isolated([&]() {
            unsetenv("H3_VERIFY_WEIGHTS_CRC");
            h3::WeightLoader wl_fast;
            if (!wl_fast.open(bad_payload_path, /*verify_payloads=*/false)) return false;
            wl_fast.close();
            setenv("H3_VERIFY_WEIGHTS_CRC", "1", 1);
            h3::WeightLoader wl_strict;
            bool rejected = !wl_strict.open(bad_payload_path, /*verify_payloads=*/false);
            unsetenv("H3_VERIFY_WEIGHTS_CRC");
            return rejected;
        }, 0, diag);
        record("H4o", "WeightLoader default fast open + H3_VERIFY_WEIGHTS_CRC=1 strict payload check", ok, diag);
    }
}

// ---- Test H5 / H9: H3CondCache atomic save, round-trip, tamper & forged-header OOM rejection ----
void test_h5_h9_h3cond_security(const fs::path& tmpdir) {
    // 5a. Round-trip + atomic save (no leftover .tmp.* file)
    h3::H3CondCache src;
    src.text_len = 4;
    src.text_embeds.resize(4 * 5120);
    for (size_t i = 0; i < src.text_embeds.size(); ++i) src.text_embeds[i] = static_cast<float>(i % 97) * 0.01f;
    src.token_tags = {1, 0, 0, 1};
    h3::H3CondCache::RefLat rl;
    rl.t = 1; rl.h = 2; rl.w = 2;
    rl.latent.assign(24 * 1 * 2 * 2, 0.125f);
    src.ref_latents.push_back(rl);

    fs::path cond_path = tmpdir / "valid.h3cond";
    bool saved = h3::save_h3cond(cond_path.string(), src);
    bool no_tmp_left = true;
    for (const auto& ent : fs::directory_iterator(tmpdir)) {
        if (ent.path().filename().string().find(".tmp.") != std::string::npos) no_tmp_left = false;
    }
    h3::H3CondCache dst;
    bool loaded = saved && h3::load_h3cond(cond_path.string(), dst);
    bool exact = loaded && dst.text_len == src.text_len &&
                 dst.text_embeds == src.text_embeds &&
                 dst.token_tags == src.token_tags &&
                 dst.ref_latents.size() == 1 &&
                 dst.ref_latents[0].latent == src.ref_latents[0].latent;
    record("H5a", "H3CondCache atomic save + byte-exact reload + zero leftover .tmp files",
           saved && no_tmp_left && exact);

    // 5b. 1-bit payload tamper rejected
    {
        fs::path tamper = tmpdir / "tamper.h3cond";
        fs::copy_file(cond_path, tamper, fs::copy_options::overwrite_existing);
        std::fstream f(tamper, std::ios::binary | std::ios::in | std::ios::out);
        f.seekg(32);
        char b = 0;
        f.read(&b, 1);
        b ^= 0x01;
        f.seekp(32);
        f.write(&b, 1);
        f.close();
        h3::H3CondCache out;
        record("H5b", "load_h3cond rejects 1-bit payload corruption via SHA-256",
               !h3::load_h3cond(tamper.string(), out));
    }

    // 5c. Legacy H3COND01 / bad magic rejected
    {
        fs::path bad = tmpdir / "legacy.h3cond";
        std::ofstream f(bad, std::ios::binary | std::ios::trunc);
        f.write("H3COND01", 8);
        uint32_t zeros[8] = {};
        f.write(reinterpret_cast<const char*>(zeros), sizeof(zeros));
        f.close();
        h3::H3CondCache out;
        record("H5c", "load_h3cond rejects legacy/bad magic H3COND01",
               !h3::load_h3cond(bad.string(), out));
    }

    // 5d. Forged-header OOM DoS test (CRITICAL!):
    // Write a tiny 64-byte file claiming H3CND002/H3CND003 with text_len=100000 (~2.05 GiB vector!).
    // Run in isolated child with 512 MiB RLIMIT_AS: pre-fix load_h3cond tries to resize(2.05 GiB)
    // BEFORE verifying file size -> throws std::bad_alloc (FAIL)! Fixed load_h3cond checks file size
    // upfront and returns false cleanly using ~0 B RAM (PASS)!
    auto test_forged_oom = [&](const char* id, const char* desc, const char magic[8], uint32_t ver,
                               int32_t text_len, uint32_t n_refs) {
        fs::path p = tmpdir / (std::string(id) + ".h3cond");
        std::ofstream f(p, std::ios::binary | std::ios::trunc);
        f.write(magic, 8);
        f.write(reinterpret_cast<const char*>(&ver), 4);
        f.write(reinterpret_cast<const char*>(&text_len), 4);
        f.write(reinterpret_cast<const char*>(&n_refs), 4);
        std::vector<uint8_t> pad(44, 0);
        f.write(reinterpret_cast<const char*>(pad.data()), static_cast<std::streamsize>(pad.size()));
        f.close();

        std::string diag;
        // 512 MiB virtual address cap catches any multi-GB blind resize()!
        bool ok = run_isolated([&]() {
            h3::H3CondCache out;
            return !h3::load_h3cond(p.string(), out);
        }, 512ULL * 1024ULL * 1024ULL, diag);
        record(id, desc, ok, diag);
    };

    test_forged_oom("H5d", "load_h3cond rejects 64B forged H3CND002 (text_len=100000) without OOM alloc",
                    "H3CND002", 2, 100000, 0);
    test_forged_oom("H5e", "load_h3cond rejects 64B forged H3CND003 (text_len=100000) without OOM alloc",
                    "H3CND003", 3, 100000, 0);
    test_forged_oom("H5f", "load_h3cond rejects negative/overflow text_len=INT32_MAX without OOM",
                    "H3CND002", 2, std::numeric_limits<int32_t>::max(), 0);
}

} // namespace

int main() {
    fs::path tmpdir = fs::temp_directory_path() / ("h3_p0_test_" + std::to_string(static_cast<long>(::getpid())));
    std::error_code ec;
    fs::create_directories(tmpdir, ec);

    std::printf("=== H3-ascend Sprint 0 P0/P1 C++ Regression Suite (CPU-Only) ===\n");
    test_h1_op_cache_key_scale();
    test_h2_op_cache_lru_and_concurrency();
    test_h3_qwen3vl_sha256_tail_half();
    test_h4_crc32_and_weight_loader(tmpdir);
    test_h5_h9_h3cond_security(tmpdir);

    fs::remove_all(tmpdir, ec);
    std::printf("=== Summary: %d PASS, %d FAIL ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}

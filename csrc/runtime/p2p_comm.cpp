#include "p2p_comm.h"

#include <cstdlib>
#include <stdexcept>
#include <string>

namespace h3 {

P2PComm::P2PComm(AclEnv& env) : env_(env) {}

void P2PComm::send_async(int src_die, const void* src_dev, void* dst_dev, size_t bytes) {
    if (bytes == 0) return;
    auto& dc = env_.die(src_die);
    dc.set_current();
    aclError err = aclrtMemcpyAsync(
        dst_dev, bytes, src_dev, bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, dc.comm_stream);
    if (err != ACL_SUCCESS) {
        throw std::runtime_error("P2PComm::send_async failed: " + std::to_string(err));
    }
}

void P2PComm::send_recv_bidi(
    const void* d0_src, void* d1_dst, size_t bytes01,
    const void* d1_src, void* d0_dst, size_t bytes10,
    bool sync) {
    if (env_.num_dies() < 2) {
        throw std::runtime_error("P2PComm::send_recv_bidi requires at least 2 dies");
    }
    auto& dc0 = env_.die(0);
    auto& dc1 = env_.die(1);

    if (bytes01 > 0) {
        dc0.set_current();
        aclError err = aclrtMemcpyAsync(
            d1_dst, bytes01, d0_src, bytes01, ACL_MEMCPY_DEVICE_TO_DEVICE, dc0.comm_stream);
        if (err != ACL_SUCCESS) {
            throw std::runtime_error("P2PComm 0->1 failed: " + std::to_string(err));
        }
    }
    if (bytes10 > 0) {
        dc1.set_current();
        aclError err = aclrtMemcpyAsync(
            d0_dst, bytes10, d1_src, bytes10, ACL_MEMCPY_DEVICE_TO_DEVICE, dc1.comm_stream);
        if (err != ACL_SUCCESS) {
            throw std::runtime_error("P2PComm 1->0 failed: " + std::to_string(err));
        }
    }
    if (sync) sync_both();
}

void P2PComm::all_gather_sp2(
    const void* d0_local, size_t bytes0,
    const void* d1_local, size_t bytes1,
    void* d0_full, void* d1_full,
    bool sync) {
    if (env_.num_dies() < 2) {
        throw std::runtime_error("P2PComm::all_gather_sp2 requires at least 2 dies");
    }
    auto* d0_hi = static_cast<uint8_t*>(d0_full) + bytes0;
    auto* d1_hi = static_cast<uint8_t*>(d1_full) + bytes0;

    // Cross-die P2P: Die 0 -> Die 1 low half, Die 1 -> Die 0 high half
    send_recv_bidi(d0_local, d1_full, bytes0, d1_local, d0_hi, bytes1, false);

    // Local halves (skip if already in-place)
    if (d0_local != d0_full && bytes0 > 0) {
        auto& dc0 = env_.die(0);
        dc0.set_current();
        aclError err = aclrtMemcpyAsync(
            d0_full, bytes0, d0_local, bytes0, ACL_MEMCPY_DEVICE_TO_DEVICE, dc0.comm_stream);
        if (err != ACL_SUCCESS) {
            throw std::runtime_error("P2PComm local copy die0 failed: " + std::to_string(err));
        }
    }
    if (d1_local != static_cast<const void*>(d1_hi) && bytes1 > 0) {
        auto& dc1 = env_.die(1);
        dc1.set_current();
        aclError err = aclrtMemcpyAsync(
            d1_hi, bytes1, d1_local, bytes1, ACL_MEMCPY_DEVICE_TO_DEVICE, dc1.comm_stream);
        if (err != ACL_SUCCESS) {
            throw std::runtime_error("P2PComm local copy die1 failed: " + std::to_string(err));
        }
    }
    if (sync) sync_both();
}

void P2PComm::all_gather_bnsd_sp2(
    const void* d0_local, int64_t s0,
    const void* d1_local, int64_t s1,
    void* d0_full, void* d1_full,
    int64_t H, int64_t Dh,
    size_t elem_bytes,
    bool sync) {
    if (env_.num_dies() < 2) {
        throw std::runtime_error("P2PComm::all_gather_bnsd_sp2 requires at least 2 dies");
    }
    const size_t row0_bytes = static_cast<size_t>(s0) * static_cast<size_t>(Dh) * elem_bytes;
    const size_t row1_bytes = static_cast<size_t>(s1) * static_cast<size_t>(Dh) * elem_bytes;
    const size_t full_pitch = static_cast<size_t>(s0 + s1) * static_cast<size_t>(Dh) * elem_bytes;
    const size_t height = static_cast<size_t>(H);

    auto* d0_hi = static_cast<uint8_t*>(d0_full) + row0_bytes;
    auto* d1_hi = static_cast<uint8_t*>(d1_full) + row0_bytes;

    auto& dc0 = env_.die(0);
    auto& dc1 = env_.die(1);

    // Ascend 310P aclrtMemcpy2dAsync enforces a ~8 MiB pitch cap (ACL_ERROR_INVALID_PARAM 107000)
    // on long sequences (S > ~24K, full_pitch > 6 MiB). Automatically fall back to per-head 1D
    // aclrtMemcpyAsync transfers (zero pitch cap, full SDMA wire speed) inside P2PComm (H11).
    static constexpr size_t kMax2dPitchBytes = 6ULL << 20;
    static const bool force_1d = (std::getenv("H3_FORCE_1D_ALLGATHER") != nullptr);
    if (force_1d || full_pitch > kMax2dPitchBytes) {
        const auto* s0p = static_cast<const uint8_t*>(d0_local);
        const auto* s1p = static_cast<const uint8_t*>(d1_local);
        auto* f0p = static_cast<uint8_t*>(d0_full);
        auto* f1p = static_cast<uint8_t*>(d1_full);

        dc0.set_current();
        for (size_t h = 0; h < height; ++h) {
            const void* src = s0p + h * row0_bytes;
            aclError e = aclrtMemcpyAsync(
                f1p + h * full_pitch, row0_bytes, src, row0_bytes,
                ACL_MEMCPY_DEVICE_TO_DEVICE, dc0.comm_stream);
            if (e != ACL_SUCCESS) throw std::runtime_error("P2PComm 1d 0->1 failed: " + std::to_string(e));

            e = aclrtMemcpyAsync(
                f0p + h * full_pitch, row0_bytes, src, row0_bytes,
                ACL_MEMCPY_DEVICE_TO_DEVICE, dc0.comm_stream);
            if (e != ACL_SUCCESS) throw std::runtime_error("P2PComm 1d 0->0 failed: " + std::to_string(e));
        }

        dc1.set_current();
        for (size_t h = 0; h < height; ++h) {
            const void* src = s1p + h * row1_bytes;
            aclError e = aclrtMemcpyAsync(
                f0p + h * full_pitch + row0_bytes, row1_bytes, src, row1_bytes,
                ACL_MEMCPY_DEVICE_TO_DEVICE, dc1.comm_stream);
            if (e != ACL_SUCCESS) throw std::runtime_error("P2PComm 1d 1->0 failed: " + std::to_string(e));

            e = aclrtMemcpyAsync(
                f1p + h * full_pitch + row0_bytes, row1_bytes, src, row1_bytes,
                ACL_MEMCPY_DEVICE_TO_DEVICE, dc1.comm_stream);
            if (e != ACL_SUCCESS) throw std::runtime_error("P2PComm 1d 1->1 failed: " + std::to_string(e));
        }

        if (sync) sync_both();
        return;
    }

    // Die 0 sends its [H, s0, Dh] to Die 1 [H, 0..s0, Dh] and copies locally
    dc0.set_current();
    aclError e = aclrtMemcpy2dAsync(
        d1_full, full_pitch, d0_local, row0_bytes, row0_bytes, height,
        ACL_MEMCPY_DEVICE_TO_DEVICE, dc0.comm_stream);
    if (e != ACL_SUCCESS) throw std::runtime_error("P2PComm 2d 0->1 failed: " + std::to_string(e));

    e = aclrtMemcpy2dAsync(
        d0_full, full_pitch, d0_local, row0_bytes, row0_bytes, height,
        ACL_MEMCPY_DEVICE_TO_DEVICE, dc0.comm_stream);
    if (e != ACL_SUCCESS) throw std::runtime_error("P2PComm 2d 0->0 failed: " + std::to_string(e));

    // Die 1 sends its [H, s1, Dh] to Die 0 [H, s0..s0+s1, Dh] and copies locally
    dc1.set_current();
    e = aclrtMemcpy2dAsync(
        d0_hi, full_pitch, d1_local, row1_bytes, row1_bytes, height,
        ACL_MEMCPY_DEVICE_TO_DEVICE, dc1.comm_stream);
    if (e != ACL_SUCCESS) throw std::runtime_error("P2PComm 2d 1->0 failed: " + std::to_string(e));

    e = aclrtMemcpy2dAsync(
        d1_hi, full_pitch, d1_local, row1_bytes, row1_bytes, height,
        ACL_MEMCPY_DEVICE_TO_DEVICE, dc1.comm_stream);
    if (e != ACL_SUCCESS) throw std::runtime_error("P2PComm 2d 1->1 failed: " + std::to_string(e));

    if (sync) sync_both();
}

void P2PComm::sync_both() {
    env_.die(0).sync_comm();
    env_.die(1).sync_comm();
}

} // namespace h3

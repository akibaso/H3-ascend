#pragma once

#include "acl_env.h"
#include <cstddef>
#include <cstdint>

namespace h3 {

// Direct on-chip SDMA P2P communicator between Die 0 and Die 1 on dual-die Ascend 310P3.
class H3_API P2PComm {
public:
    explicit P2PComm(AclEnv& env);

    // One-way SDMA P2P copy: src_die -> dst_die on src_die comm_stream.
    void send_async(int src_die, const void* src_dev, void* dst_dev, size_t bytes);

    // Concurrent bidirectional SDMA P2P exchange between Die 0 and Die 1.
    // Die 0 sends d0_src -> d1_dst (bytes01) while Die 1 sends d1_src -> d0_dst (bytes10).
    void send_recv_bidi(
        const void* d0_src, void* d1_dst, size_t bytes01,
        const void* d1_src, void* d0_dst, size_t bytes10,
        bool sync = true);

    // SP-2 AllGather for contiguous flat buffers:
    //   d0_full = [d0_local (bytes0) | d1_local (bytes1)]
    //   d1_full = [d0_local (bytes0) | d1_local (bytes1)]
    // If d0_local == d0_full (or d1_local == d1_full + bytes0), skips redundant local copy.
    void all_gather_sp2(
        const void* d0_local, size_t bytes0,
        const void* d1_local, size_t bytes1,
        void* d0_full, void* d1_full,
        bool sync = true);

    // SP-2 AllGather for BNSD tensors [H, S_local, Dh] FP16 -> [H, S0 + S1, Dh] FP16.
    // Uses 2D SDMA transfers (aclrtMemcpy2dAsync) so no extra transpose is needed.
    void all_gather_bnsd_sp2(
        const void* d0_local, int64_t s0,
        const void* d1_local, int64_t s1,
        void* d0_full, void* d1_full,
        int64_t H, int64_t Dh,
        size_t elem_bytes = 2,
        bool sync = true);

    void sync_both();

private:
    AclEnv& env_;
};

} // namespace h3

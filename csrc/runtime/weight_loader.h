#pragma once

#include "acl_env.h"
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace h3 {

enum class H3DType : uint32_t {
    F32  = 0,
    F16  = 1,
    BF16 = 2,
    I8   = 3,
    I32  = 4,
    U8   = 5,
};

enum class H3Format : uint32_t {
    ND           = 0,
    FRACTAL_NZ_B = 1, // INT8 [N, K] packed as {K/32, N/16, 16, 32}
};

#pragma pack(push, 1)
struct H3BinHeader {
    char     magic[8];        // "H3BIN001"
    uint32_t version;         // 1
    uint32_t num_tensors;
    uint64_t index_offset;    // 64
    uint64_t index_bytes;
    uint64_t data_offset;     // 64-byte aligned
    uint64_t total_file_size;
    uint32_t header_crc32;    // IEEE CRC32 of bytes [0..47]
    uint32_t index_crc32;     // IEEE CRC32 of index table
    uint32_t reserved[2];
};

struct H3BinTensorDesc {
    char     name[128];
    uint32_t dtype;
    uint32_t format;
    uint32_t ndim;
    uint32_t reserved0;
    int64_t  shape[4];
    uint64_t data_offset;     // 64-byte aligned absolute file offset
    uint64_t data_bytes;
    uint32_t data_crc32;      // IEEE CRC32 of raw payload
    uint32_t reserved1;
};
#pragma pack(pop)

static_assert(sizeof(H3BinHeader) == 64, "H3BinHeader must be 64 bytes");
static_assert(sizeof(H3BinTensorDesc) == 200, "H3BinTensorDesc must be 200 bytes");

struct H3TensorView {
    std::string name;
    H3DType dtype = H3DType::F32;
    H3Format format = H3Format::ND;
    uint32_t ndim = 0;
    int64_t shape[4] = {0, 0, 0, 0};
    const void* data = nullptr; // Zero-copy mmap pointer (64-byte aligned)
    uint64_t data_bytes = 0;
    uint32_t data_crc32 = 0;
};

H3_API uint32_t h3_crc32(const void* data, size_t len, uint32_t init = 0);

// Zero-copy mmap loader for .h3bin packed weight archives with IEEE CRC32 verification.
class H3_API WeightLoader {
public:
    WeightLoader() = default;
    ~WeightLoader();

    WeightLoader(const WeightLoader&) = delete;
    WeightLoader& operator=(const WeightLoader&) = delete;

    // Open and mmap .h3bin file. Always validates magic, header_crc32, and index_crc32.
    // Set verify_payloads=true to validate every tensor payload CRC32 on open.
    bool open(const std::string& path, bool verify_payloads = false);
    void close();

    bool is_open() const { return base_ != nullptr; }
    size_t num_tensors() const { return views_.size(); }
    const std::vector<H3TensorView>& tensors() const { return views_; }

    const H3TensorView* find(const std::string& name) const;
    bool verify_tensor_crc32(const std::string& name) const;
    bool verify_all_crc32() const;

    // Upload tensor directly from mmap to Ascend device memory.
    void* upload_to_device(AclEnv& env, int die_id, const std::string& name) const;

    const std::string& last_error() const { return last_err_; }

private:
    int fd_ = -1;
    void* base_ = nullptr;
    size_t file_size_ = 0;
    std::vector<H3TensorView> views_;
    std::unordered_map<std::string, size_t> index_;
    std::string last_err_;
};

} // namespace h3

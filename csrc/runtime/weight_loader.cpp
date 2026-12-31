#include "weight_loader.h"

#include <array>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace h3 {

namespace {

constexpr std::array<uint32_t, 256> make_crc32_table() noexcept {
    std::array<uint32_t, 256> t{};
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t c = i;
        for (int k = 0; k < 8; ++k) {
            c = (c & 1U) ? (0xEDB88320U ^ (c >> 1)) : (c >> 1);
        }
        t[i] = c;
    }
    return t;
}

constexpr std::array<uint32_t, 256> kCrc32Table = make_crc32_table();

inline uint64_t dtype_elem_bytes(uint32_t dt) noexcept {
    switch (static_cast<H3DType>(dt)) {
        case H3DType::F32:
        case H3DType::I32:
            return 4;
        case H3DType::F16:
        case H3DType::BF16:
            return 2;
        case H3DType::I8:
        case H3DType::U8:
            return 1;
        default:
            return 0;
    }
}

} // namespace

uint32_t h3_crc32(const void* data, size_t len, uint32_t init) {
    const auto* p = static_cast<const uint8_t*>(data);
    uint32_t crc = init ^ 0xFFFFFFFFU;
    for (size_t i = 0; i < len; ++i) {
        crc = kCrc32Table[(crc ^ p[i]) & 0xFFU] ^ (crc >> 8);
    }
    return crc ^ 0xFFFFFFFFU;
}

WeightLoader::~WeightLoader() {
    close();
}

void WeightLoader::close() {
    views_.clear();
    index_.clear();
    if (base_ && base_ != MAP_FAILED) {
        munmap(base_, file_size_);
    }
    base_ = nullptr;
    file_size_ = 0;
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
}

bool WeightLoader::open(const std::string& path, bool verify_payloads) {
    close();
    if (!verify_payloads) {
        const char* env_crc = std::getenv("H3_VERIFY_WEIGHTS_CRC");
        if (env_crc && std::strcmp(env_crc, "1") == 0) {
            verify_payloads = true;
        }
    }
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        last_err_ = "Failed to open " + path;
        return false;
    }
    struct stat st{};
    if (fstat(fd_, &st) != 0 || st.st_size < 0 ||
        static_cast<uint64_t>(st.st_size) < sizeof(H3BinHeader)) {
        last_err_ = "Invalid or truncated .h3bin file: " + path;
        close();
        return false;
    }
    file_size_ = static_cast<size_t>(st.st_size);
    (void)posix_fadvise(fd_, 0, 0, POSIX_FADV_SEQUENTIAL);
    base_ = mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (base_ == MAP_FAILED) {
        base_ = nullptr;
        last_err_ = "mmap failed for " + path;
        close();
        return false;
    }
    (void)madvise(base_, file_size_, MADV_SEQUENTIAL);

    const auto* bytes = static_cast<const uint8_t*>(base_);
    H3BinHeader hdr{};
    std::memcpy(&hdr, bytes, sizeof(H3BinHeader));

    if (std::memcmp(hdr.magic, "H3BIN001", 8) != 0 || hdr.version != 1) {
        last_err_ = "Bad magic or version in " + path;
        close();
        return false;
    }
    if (hdr.total_file_size != file_size_) {
        last_err_ = "File size mismatch: header=" + std::to_string(hdr.total_file_size) +
                    " actual=" + std::to_string(file_size_);
        close();
        return false;
    }
    const uint32_t hcrc = h3_crc32(bytes, 48);
    if (hcrc != hdr.header_crc32) {
        last_err_ = "Header CRC32 mismatch";
        close();
        return false;
    }
    // Overflow-safe bounds validation (CWE-190): use subtraction instead of addition.
    if (hdr.index_offset > file_size_ ||
        hdr.index_bytes > file_size_ - hdr.index_offset ||
        hdr.data_offset > file_size_ ||
        static_cast<uint64_t>(hdr.num_tensors) > file_size_ / sizeof(H3BinTensorDesc) ||
        hdr.index_bytes != static_cast<uint64_t>(hdr.num_tensors) * sizeof(H3BinTensorDesc)) {
        last_err_ = "Corrupt index range in header";
        close();
        return false;
    }
    const uint32_t icrc = h3_crc32(bytes + hdr.index_offset, hdr.index_bytes);
    if (icrc != hdr.index_crc32) {
        last_err_ = "Index CRC32 mismatch";
        close();
        return false;
    }

    views_.reserve(hdr.num_tensors);
    index_.reserve(hdr.num_tensors);
    for (uint32_t i = 0; i < hdr.num_tensors; ++i) {
        H3BinTensorDesc desc{};
        std::memcpy(&desc, bytes + hdr.index_offset + static_cast<size_t>(i) * sizeof(H3BinTensorDesc),
                    sizeof(desc));

        // Bounded name extraction before any error formatting (CWE-125).
        const size_t name_len = strnlen(desc.name, sizeof(desc.name));
        if (name_len == 0) {
            last_err_ = "Empty tensor name at index " + std::to_string(i);
            close();
            return false;
        }
        std::string tname(desc.name, name_len);

        // Overflow-safe payload bounds check (CWE-190).
        if (desc.data_offset > file_size_ || desc.data_bytes > file_size_ - desc.data_offset) {
            last_err_ = "Tensor payload out of bounds: " + tname;
            close();
            return false;
        }

        // Strict dtype, format, ndim, shape, and byte-size consistency checks (H4).
        const uint64_t elem_bytes = dtype_elem_bytes(desc.dtype);
        if (elem_bytes == 0) {
            last_err_ = "Invalid tensor dtype for " + tname;
            close();
            return false;
        }
        if (desc.format > static_cast<uint32_t>(H3Format::FRACTAL_NZ_B)) {
            last_err_ = "Invalid tensor format for " + tname;
            close();
            return false;
        }
        if (desc.ndim > 4) {
            last_err_ = "Invalid tensor ndim (>4) for " + tname;
            close();
            return false;
        }
        uint64_t numel = 1;
        for (uint32_t d = 0; d < desc.ndim; ++d) {
            if (desc.shape[d] < 0) {
                last_err_ = "Negative tensor shape dim for " + tname;
                close();
                return false;
            }
            const uint64_t dim = static_cast<uint64_t>(desc.shape[d]);
            if (dim > 0 && numel > std::numeric_limits<uint64_t>::max() / dim) {
                last_err_ = "Tensor shape numel overflow for " + tname;
                close();
                return false;
            }
            numel *= dim;
        }
        if (numel > std::numeric_limits<uint64_t>::max() / elem_bytes) {
            last_err_ = "Tensor byte size overflow for " + tname;
            close();
            return false;
        }
        const uint64_t expected_bytes = numel * elem_bytes;
        if (static_cast<H3Format>(desc.format) == H3Format::FRACTAL_NZ_B) {
            if (static_cast<H3DType>(desc.dtype) != H3DType::I8 || desc.ndim != 2 ||
                (desc.shape[0] % 16) != 0 || (desc.shape[1] % 32) != 0) {
                last_err_ = "Invalid FRACTAL_NZ_B metadata for " + tname;
                close();
                return false;
            }
        }
        if (desc.data_bytes != expected_bytes) {
            last_err_ = "Tensor byte count mismatch for " + tname + ": header=" +
                        std::to_string(desc.data_bytes) + " expected=" + std::to_string(expected_bytes);
            close();
            return false;
        }

        H3TensorView tv;
        tv.name = std::move(tname);
        tv.dtype = static_cast<H3DType>(desc.dtype);
        tv.format = static_cast<H3Format>(desc.format);
        tv.ndim = desc.ndim;
        for (int d = 0; d < 4; ++d) tv.shape[d] = desc.shape[d];
        tv.data = bytes + desc.data_offset;
        tv.data_bytes = desc.data_bytes;
        tv.data_crc32 = desc.data_crc32;

        if (verify_payloads) {
            uint32_t pcrc = h3_crc32(tv.data, tv.data_bytes);
            if (pcrc != tv.data_crc32) {
                last_err_ = "Payload CRC32 mismatch for tensor: " + tv.name;
                close();
                return false;
            }
        }
        index_[tv.name] = views_.size();
        views_.push_back(std::move(tv));
    }
    return true;
}

const H3TensorView* WeightLoader::find(const std::string& name) const {
    auto it = index_.find(name);
    if (it == index_.end()) return nullptr;
    return &views_[it->second];
}

bool WeightLoader::verify_tensor_crc32(const std::string& name) const {
    const auto* tv = find(name);
    if (!tv) return false;
    return h3_crc32(tv->data, tv->data_bytes) == tv->data_crc32;
}

bool WeightLoader::verify_all_crc32() const {
    for (const auto& tv : views_) {
        if (h3_crc32(tv.data, tv.data_bytes) != tv.data_crc32) return false;
    }
    return true;
}

void* WeightLoader::upload_to_device(AclEnv& env, int die_id, const std::string& name) const {
    const auto* tv = find(name);
    if (!tv) throw std::runtime_error("WeightLoader::upload_to_device missing tensor: " + name);
    void* dev = env.alloc_device(die_id, tv->data_bytes);
    env.memcpy_h2d(die_id, dev, tv->data, tv->data_bytes);
    return dev;
}

} // namespace h3

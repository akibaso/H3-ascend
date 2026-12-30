#include "weight_loader.h"

#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace h3 {

uint32_t h3_crc32(const void* data, size_t len, uint32_t init) {
    static uint32_t table[256];
    static bool ready = false;
    if (!ready) {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1U) ? (0xEDB88320U ^ (c >> 1)) : (c >> 1);
            }
            table[i] = c;
        }
        ready = true;
    }
    const auto* p = static_cast<const uint8_t*>(data);
    uint32_t crc = init ^ 0xFFFFFFFFU;
    for (size_t i = 0; i < len; ++i) {
        crc = table[(crc ^ p[i]) & 0xFFU] ^ (crc >> 8);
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
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        last_err_ = "Failed to open " + path;
        return false;
    }
    struct stat st{};
    if (fstat(fd_, &st) != 0 || static_cast<size_t>(st.st_size) < sizeof(H3BinHeader)) {
        last_err_ = "Invalid or truncated .h3bin file: " + path;
        close();
        return false;
    }
    file_size_ = static_cast<size_t>(st.st_size);
    base_ = mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (base_ == MAP_FAILED) {
        base_ = nullptr;
        last_err_ = "mmap failed for " + path;
        close();
        return false;
    }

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
    if (hdr.index_offset + hdr.index_bytes > file_size_ ||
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
        std::memcpy(&desc, bytes + hdr.index_offset + i * sizeof(H3BinTensorDesc), sizeof(desc));
        if (desc.data_offset + desc.data_bytes > file_size_) {
            last_err_ = "Tensor payload out of bounds: " + std::string(desc.name);
            close();
            return false;
        }
        H3TensorView tv;
        tv.name = std::string(desc.name, strnlen(desc.name, sizeof(desc.name)));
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

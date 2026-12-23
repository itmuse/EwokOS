#include "kllm/expert_pack.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <stdexcept>

namespace kllm {

namespace {

constexpr char kMagic[8] = {'Q', '4', 'O', 'E', 'X', 'P', '0', '1'};
constexpr uint32_t kVersion = 2;
constexpr uint64_t kSlotAlign = 4096;

// The on-disk layout, kept byte-identical to repack's pack_format.hpp.
struct PackHeader {
  char magic[8];
  uint32_t version;
  uint32_t n_layers;
  uint32_t n_experts;
  uint32_t reserved;
  uint64_t index_off;
  uint64_t data_off;
  uint64_t slot_of_off;
};
static_assert(sizeof(PackHeader) == 48, "pack header must stay 48 bytes");

struct PackLayerRec {
  uint64_t slot_off;
  uint64_t slot_bytes;
  uint64_t gate_bytes;
  uint64_t up_bytes;
  uint64_t down_bytes;
  uint64_t gate_nelem;
  uint64_t up_nelem;
  uint64_t down_nelem;
  uint32_t gate_type;
  uint32_t up_type;
  uint32_t down_type;
  uint32_t reserved;
};
static_assert(sizeof(PackLayerRec) == 80, "pack layer record must stay 80 bytes");

void read_exact(int fd, uint64_t offset, void* dst, uint64_t len, const std::string& path) {
  uint8_t* out = static_cast<uint8_t*>(dst);
  while (len > 0) {
    const ssize_t n = ::pread(fd, out, len, static_cast<off_t>(offset));
    if (n < 0) {
      if (errno == EINTR) continue;
      throw std::runtime_error("pread failed on " + path + ": " + std::strerror(errno));
    }
    if (n == 0) throw std::runtime_error("short read (EOF) on " + path);
    out += n;
    offset += static_cast<uint64_t>(n);
    len -= static_cast<uint64_t>(n);
  }
}

}  // namespace

ExpertPack ExpertPack::open(const std::string& path, const TensorIndex& index) {
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    throw std::runtime_error("open failed on " + path + ": " + std::strerror(errno));
  }
  struct stat st {};
  if (::fstat(fd, &st) != 0) {
    const int e = errno;
    ::close(fd);
    throw std::runtime_error("fstat failed on " + path + ": " + std::strerror(e));
  }
  ExpertPack pack;
  pack.file_size_ = static_cast<uint64_t>(st.st_size);

  try {
    PackHeader h{};
    read_exact(fd, 0, &h, sizeof(h), path);
    if (std::memcmp(h.magic, kMagic, sizeof(kMagic)) != 0) {
      throw std::runtime_error(path + " is not an experts.pack");
    }
    if (h.version != kVersion) {
      throw std::runtime_error(path + " is version " + std::to_string(h.version) +
                               ", this build reads version " + std::to_string(kVersion));
    }

    // The index's own layer order is the pack's dense order: both sort the
    // block indices that carry routed experts.
    const std::vector<ExpertEntry>& entries = index.experts();
    const uint32_t n_experts = index.n_experts();
    if (n_experts == 0) throw std::runtime_error("model has no routed experts");
    if (h.n_experts != n_experts) {
      throw std::runtime_error(path + " holds " + std::to_string(h.n_experts) +
                               " experts per layer, the model has " +
                               std::to_string(n_experts));
    }
    if (entries.size() % n_experts != 0) {
      throw std::runtime_error("expert index is not a whole number of layers");
    }
    const size_t n_layers = entries.size() / n_experts;
    if (h.n_layers != n_layers) {
      throw std::runtime_error(path + " holds " + std::to_string(h.n_layers) +
                               " layers, the model has " + std::to_string(n_layers));
    }

    std::vector<PackLayerRec> recs(n_layers);
    read_exact(fd, h.index_off, recs.data(), recs.size() * sizeof(PackLayerRec), path);
    pack.slot_of_.resize(n_layers * n_experts);
    read_exact(fd, h.slot_of_off, pack.slot_of_.data(),
               pack.slot_of_.size() * sizeof(uint16_t), path);

    pack.n_experts_ = n_experts;
    pack.layer_ids_.reserve(n_layers);
    pack.recs_.reserve(n_layers);
    pack.order_.resize(n_layers);
    for (size_t li = 0; li < n_layers; ++li) {
      const ExpertEntry& ref = entries[li * n_experts];
      const PackLayerRec& r = recs[li];
      const std::string where =
          path + " layer " + std::to_string(ref.layer) + ": ";

      // Every per-expert shape has to agree with the GGUF, or the slot decodes
      // to something the kernels were never given.
      if (r.gate_bytes != ref.gate.nbytes || r.up_bytes != ref.up.nbytes ||
          r.down_bytes != ref.down.nbytes) {
        throw std::runtime_error(where + "gate/up/down byte counts differ from the GGUF");
      }
      if (r.gate_nelem != ref.gate.nelements || r.up_nelem != ref.up.nelements ||
          r.down_nelem != ref.down.nelements) {
        throw std::runtime_error(where + "gate/up/down element counts differ from the GGUF");
      }
      if (r.gate_type != static_cast<uint32_t>(ref.gate.type) ||
          r.up_type != static_cast<uint32_t>(ref.up.type) ||
          r.down_type != static_cast<uint32_t>(ref.down.type)) {
        throw std::runtime_error(where + "gate/up/down types differ from the GGUF");
      }
      if (r.slot_bytes < r.gate_bytes + r.up_bytes + r.down_bytes ||
          r.slot_bytes % kSlotAlign != 0) {
        throw std::runtime_error(where + "slot size does not hold gate+up+down aligned");
      }
      if (r.slot_off < h.data_off ||
          r.slot_off + r.slot_bytes * n_experts > pack.file_size_) {
        throw std::runtime_error(where + "slots extend past the end of the file");
      }

      Rec out;
      out.slot_off = r.slot_off;
      out.slot_bytes = r.slot_bytes;
      out.gate_bytes = r.gate_bytes;
      out.up_bytes = r.up_bytes;
      out.down_bytes = r.down_bytes;
      out.gate_nelem = r.gate_nelem;
      out.up_nelem = r.up_nelem;
      out.down_nelem = r.down_nelem;
      out.gate_type = ref.gate.type;
      out.up_type = ref.up.type;
      out.down_type = ref.down.type;
      pack.recs_.push_back(out);
      pack.layer_ids_.push_back(ref.layer);

      // A slot_of that is not a permutation means some slot was written twice
      // and another kept whatever the file had before.
      std::vector<uint32_t>& order = pack.order_[li];
      order.assign(n_experts, UINT32_MAX);
      for (uint32_t e = 0; e < n_experts; ++e) {
        const uint32_t s = pack.slot_of_[li * n_experts + e];
        if (s >= n_experts || order[s] != UINT32_MAX) {
          throw std::runtime_error(where + "slot_of is not a permutation");
        }
        order[s] = e;
      }
    }
  } catch (...) {
    ::close(fd);
    throw;
  }
  ::close(fd);
  return pack;
}

uint32_t ExpertPack::dense(uint32_t layer) const {
  const auto it = std::lower_bound(layer_ids_.begin(), layer_ids_.end(), layer);
  if (it == layer_ids_.end() || *it != layer) {
    throw std::out_of_range("layer " + std::to_string(layer) + " has no experts in the pack");
  }
  return static_cast<uint32_t>(it - layer_ids_.begin());
}

ExpertEntry ExpertPack::entry(uint32_t layer, uint32_t expert, uint32_t shard) const {
  const uint32_t li = dense(layer);
  if (expert >= n_experts_) throw std::out_of_range("expert index out of range");
  const Rec& r = recs_[li];
  const uint64_t slot = slot_of_[static_cast<size_t>(li) * n_experts_ + expert];
  const uint64_t base = r.slot_off + slot * r.slot_bytes;

  ExpertEntry e;
  e.layer = layer;
  e.expert = expert;
  e.gate.file_offset = base;
  e.gate.nbytes = r.gate_bytes;
  e.gate.type = r.gate_type;
  e.gate.shard = shard;
  e.gate.nelements = r.gate_nelem;
  e.up.file_offset = base + r.gate_bytes;
  e.up.nbytes = r.up_bytes;
  e.up.type = r.up_type;
  e.up.shard = shard;
  e.up.nelements = r.up_nelem;
  e.down.file_offset = base + r.gate_bytes + r.up_bytes;
  e.down.nbytes = r.down_bytes;
  e.down.type = r.down_type;
  e.down.shard = shard;
  e.down.nelements = r.down_nelem;
  return e;
}

const std::vector<uint32_t>& ExpertPack::slot_order(uint32_t layer) const {
  return order_[dense(layer)];
}

}  // namespace kllm

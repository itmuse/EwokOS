#include "kllm/tensor_cache.hpp"

#include <algorithm>
#include <vector>

namespace kllm {

namespace {

// Copies a tensor's bytes into a device buffer.  When the shard is mapped the
// upload is a straight async copy; on EwokOS large shards are not mapped (the
// file mapping is heap-emulated and capped at 4 GiB), so the bytes are streamed
// through a small host chunk instead of holding the whole model in RAM.
void upload_tensor(const WeightStore& store, Backend& be, const TensorInfo& t, Buffer& buf) {
  if (store.mapped()) {
    be.copy_to_device_async(buf.data(), store.tensor_data(t), t.nbytes);
    return;
  }
  const uint64_t chunk = 16ull << 20;
  std::vector<uint8_t> tmp(static_cast<size_t>(std::min<uint64_t>(t.nbytes, chunk)));
  uint64_t off = 0;
  while (off < t.nbytes) {
    const uint64_t n = std::min<uint64_t>(chunk, t.nbytes - off);
    store.read(t.shard, t.file_offset + off, n, tmp.data());
    be.copy_host_visible(static_cast<uint8_t*>(buf.data()) + off, tmp.data(),
                         static_cast<size_t>(n));
    off += n;
  }
}

}  // namespace

const void* TensorCache::get(Backend& be, const TensorInfo& t) {
  if (be.kind() == DeviceKind::Cpu && store_->mapped() && !be.repacks_weights())
    return store_->tensor_data(t);

  if (store_->mapped() && !be.repacks_weights()) {
    // A mapping the backend already wraps costs nothing to read, and uploading a
    // copy of it would hold the same weights in anonymous memory a second time.
    // On a box where the expert pool alone nearly fills RAM that duplicate is the
    // difference between the pool staying resident and being swapped out.
    const void* mapped = store_->tensor_data(t);
    if (be.is_device_addressable(mapped)) return mapped;
  }

  const auto key = std::make_pair(&be, &t);
  auto it = entries_.find(key);
  if (it == entries_.end()) {
    const uint64_t rows = t.dims.size() == 2 ? t.dims[1] : 0;
    const uint64_t cols = t.dims.size() == 2 ? t.dims[0] : 0;
    const size_t storage = be.weight_storage_bytes(t.type, rows, cols, t.nbytes);
    std::unique_ptr<Buffer> buf = be.alloc(storage);
    upload_tensor(*store_, be, t, *buf);
    be.prepare_weight(buf->data(), t.type, rows, cols, t.nbytes);
    uploaded_bytes_ += t.nbytes;
    ++uploads_;
    // The device copy is now the only one this engine reads, so the mapped
    // pages are dead weight. Dropping them hands the memory back; a later read
    // of the mapping would simply fault the file back in.
    if (store_->mapped()) store_->advise_tensor(t, Advice::DontNeed);
    it = entries_.emplace(key, std::move(buf)).first;
  }
  return it->second->data();
}

void TensorCache::preload(Backend& be, const std::vector<const TensorInfo*>& tensors) {
  if (be.kind() == DeviceKind::Cpu && store_->mapped() && !be.repacks_weights()) return;
  uint64_t pending = 0;
  for (const TensorInfo* tp : tensors) {
    if (tp == nullptr) continue;
    const TensorInfo& t = *tp;
    if (store_->mapped() && !be.repacks_weights()) {
      const void* mapped = store_->tensor_data(t);
      if (be.is_device_addressable(mapped)) continue;
    }
    const auto key = std::make_pair(&be, tp);
    if (entries_.find(key) != entries_.end()) continue;
    const uint64_t rows = t.dims.size() == 2 ? t.dims[1] : 0;
    const uint64_t cols = t.dims.size() == 2 ? t.dims[0] : 0;
    const size_t storage = be.weight_storage_bytes(t.type, rows, cols, t.nbytes);
    std::unique_ptr<Buffer> buf = be.alloc(storage);
    Buffer* raw = buf.get();
    entries_.emplace(key, std::move(buf));
    upload_tensor(*store_, be, t, *raw);
    be.prepare_weight(raw->data(), t.type, rows, cols, t.nbytes);
    if (store_->mapped()) store_->advise_tensor(t, Advice::DontNeed);
    uploaded_bytes_ += t.nbytes;
    ++uploads_;
    pending += t.nbytes;
    if (pending >= (64ull << 20)) {
      be.synchronize();
      pending = 0;
    }
  }
  if (pending != 0) be.synchronize();
}

}  // namespace kllm

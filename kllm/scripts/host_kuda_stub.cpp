#include "kllm/backend.hpp"
namespace kllm {
std::unique_ptr<Backend> make_kuda_backend(const char*) { return nullptr; }
bool kuda_available() { return false; }
}  // namespace kllm

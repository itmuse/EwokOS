// kllm CLI: GGUF inference on the KUDA backend.
//
//   kllm <model.gguf> --prompt "..." [--tokens N] [--ctx N] [--temp F]
//        [--top-k N] [--top-p F] [--seed N] [--raw] [--ignore-eos]
//        [--cubin PATH] [--backend kuda|cpu] [--show-tokens]
//
// Dense llama/qwen/gemma checkpoints take the DenseEngine path; the qwen4exp
// hybrid (MoE + DeltaNet + QSA + hyper-connections + PLE) takes the legacy
// Engine path with its expert pool and paged KV cache.  Both are one-shot
// generation: the prompt is rendered through the model's chat template unless
// --raw is given, prefilled token by token with the output head skipped, and
// the reply decoded greedily or sampled from the final logits.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>
#include <cstdint>
#if !defined(__ewokos__)
extern "C" {
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
}
#endif
#include <unistd.h>
#include <sys/time.h>
#include <fcntl.h>
#include <errno.h>

#include "kllm/backend.hpp"
#include "kllm/dense.hpp"
#include "kllm/engine.hpp"
#include "kllm/sampler.hpp"
#include "kllm/tokenizer.hpp"
#include "kllm/quant.hpp"

using namespace kllm;

namespace {

double now_ms() {
  return static_cast<double>(
             std::chrono::duration_cast<std::chrono::microseconds>(
                 std::chrono::steady_clock::now().time_since_epoch())
                 .count()) /
         1000.0;
}

std::vector<uint32_t> find_stop_ids(const Tokenizer& tk) {
  std::vector<uint32_t> stops;
  stops.push_back(tk.eos_id());
  const char* names[] = {"<|eot_id|>", "<|end_of_text|>", "<|im_end|>", "<|endoftext|>",
                         "<eos>", "<turn|>", "<|tool_response>"};
  for (const char* s : names) {
    const int32_t id = tk.token_id(s);
    if (id >= 0) stops.push_back(static_cast<uint32_t>(id));
  }
  std::sort(stops.begin(), stops.end());
  stops.erase(std::unique(stops.begin(), stops.end()), stops.end());
  return stops;
}

std::string render_prompt(ModelArch arch, const Tokenizer& tk, const std::string& system_prompt,
                          const std::string& prompt) {
  if (arch == ModelArch::Qwen3) {
    return "<|im_start|>system\n" + system_prompt +
           "<|im_end|>\n<|im_start|>user\n" + prompt +
           "<|im_end|>\n<|im_start|>assistant\n";
  }
  if (arch == ModelArch::Gemma4) {
    // encode() prepends <bos> (tokenizer.ggml.add_bos_token is true).
    return "<|turn>system\n" + system_prompt +
           "<turn|>\n<|turn>user\n" + prompt + "<turn|>\n<|turn>model\n";
  }
  return (tk.adds_bos() ? std::string() : std::string("<|begin_of_text|>")) +
         "<|start_header_id|>system<|end_header_id|>\n\n" + system_prompt +
         "<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n" + prompt +
         "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n";
}

bool is_stop(uint32_t id, const std::vector<uint32_t>& stops) {
  for (uint32_t s : stops) {
    if (s == id) return true;
  }
  return false;
}

bool file_exists(const std::string& path) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return false;
  std::fclose(f);
  return true;
}

uint32_t argmax_host(const float* v, uint32_t n) {
  uint32_t best = 0;
  for (uint32_t i = 1; i < n; ++i) {
    if (v[i] > v[best]) best = i;
  }
  return best;
}

#if !defined(__ewokos__)
static bool recv_exact(int fd, void* dst, size_t n) {
  uint8_t* p = static_cast<uint8_t*>(dst);
  while (n > 0) {
    ssize_t r = ::recv(fd, p, n, 0);
    if (r < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (r == 0) return false;
    p += r;
    n -= static_cast<size_t>(r);
  }
  return true;
}

static int connect_tcp(const std::string& host, int port) {
  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) {
    std::fprintf(stderr, "kllm: socket failed\n");
    return -1;
  }
  struct sockaddr_in a;
  std::memset(&a, 0, sizeof(a));
  a.sin_family = AF_INET;
  a.sin_port = htons(static_cast<uint16_t>(port));
  if (inet_pton(AF_INET, host.c_str(), &a.sin_addr) <= 0) {
    std::fprintf(stderr, "kllm: bad fetch host %s\n", host.c_str());
    ::close(fd);
    return -1;
  }
  if (::connect(fd, reinterpret_cast<struct sockaddr*>(&a), sizeof(a)) != 0) {
    std::fprintf(stderr, "kllm: fetch connect failed\n");
    ::close(fd);
    return -1;
  }
  return fd;
}

// Streams a model image from a TCP server: an 8-byte little-endian size header
// followed by the payload. The server pauses briefly after the header so the
// client can allocate the destination buffer before the payload starts.
static uint8_t* fetch_model_to_memory(const std::string& addr, uint64_t* out_size) {
  const size_t colon = addr.rfind(':');
  if (colon == std::string::npos || colon == 0 || colon + 1 >= addr.size()) {
    std::fprintf(stderr, "kllm: --fetch expects host:port\n");
    return nullptr;
  }
  const std::string host = addr.substr(0, colon);
  const int port = std::atoi(addr.substr(colon + 1).c_str());
  if (port <= 0 || port > 65535) {
    std::fprintf(stderr, "kllm: bad fetch port\n");
    return nullptr;
  }
  int ufd = ::socket(AF_INET, SOCK_DGRAM, 0);
  struct sockaddr_in ub;
  std::memset(&ub, 0, sizeof(ub));
  ub.sin_family = AF_INET;
  ub.sin_port = htons(19999);
  if (ufd < 0 || ::bind(ufd, reinterpret_cast<struct sockaddr*>(&ub), sizeof(ub)) != 0) {
    std::fprintf(stderr, "kllm: fetch UDP bind failed\n");
    if (ufd >= 0) ::close(ufd);
    return nullptr;
  }
  struct sockaddr_in srv;
  std::memset(&srv, 0, sizeof(srv));
  srv.sin_family = AF_INET;
  srv.sin_port = htons(static_cast<uint16_t>(port));
  if (inet_pton(AF_INET, host.c_str(), &srv.sin_addr) <= 0) {
    std::fprintf(stderr, "kllm: bad fetch host\n");
    ::close(ufd);
    return nullptr;
  }
  {
    struct timeval tv;
    tv.tv_sec = 20;
    tv.tv_usec = 0;
    (void)::setsockopt(ufd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  }
  uint8_t ctrl[32];
  uint64_t size = 0;
  bool got_size = false;
  for (int attempt = 0; attempt < 5 && !got_size; ++attempt) {
    (void)::sendto(ufd, "KLLMHELO", 8, 0,
                   reinterpret_cast<struct sockaddr*>(&srv), sizeof(srv));
    const ssize_t n = ::recvfrom(ufd, ctrl, sizeof(ctrl), 0, nullptr, nullptr);
    if (n >= 16 && std::memcmp(ctrl, "KLLMSIZE", 8) == 0) {
      std::memcpy(&size, ctrl + 8, 8);
      got_size = true;
    }
  }
  if (!got_size) {
    std::fprintf(stderr, "kllm: fetch control timeout\n");
    ::close(ufd);
    return nullptr;
  }
  if (size == 0 || size > (32ull << 30)) {
    std::fprintf(stderr, "kllm: fetch size out of range\n");
    ::close(ufd);
    return nullptr;
  }
  bool got_ack = false;
  for (int attempt = 0; attempt < 5 && !got_ack; ++attempt) {
    (void)::sendto(ufd, "KLLMGO!!", 8, 0,
                   reinterpret_cast<struct sockaddr*>(&srv), sizeof(srv));
    for (int wait = 0; wait < 4 && !got_ack; ++wait) {
      const ssize_t n = ::recvfrom(ufd, ctrl, sizeof(ctrl), 0, nullptr, nullptr);
      if (n >= 8 && std::memcmp(ctrl, "KLLMACK!", 8) == 0) {
        got_ack = true;
      } else if (n >= 8 && std::memcmp(ctrl, "KLLMWARM", 8) == 0) {
        (void)::sendto(ufd, "KLLMWRM!", 8, 0,
                       reinterpret_cast<struct sockaddr*>(&srv), sizeof(srv));
      }
    }
  }
  if (!got_ack) {
    std::fprintf(stderr, "kllm: fetch go ack timeout\n");
    ::close(ufd);
    return nullptr;
  }
  const uint64_t chunk = 1400;
  const uint64_t blocks = (size + chunk - 1) / chunk;
  std::vector<uint8_t> got((blocks + 7) / 8, 0);
  ::usleep(200000);
  uint8_t* data = static_cast<uint8_t*>(std::malloc(static_cast<size_t>(size)));
  if (data == nullptr) {
    std::fprintf(stderr, "kllm: fetch alloc %llu MiB failed\n",
                 static_cast<unsigned long long>(size >> 20));
    ::close(ufd);
    return nullptr;
  }
  std::fprintf(stderr, "fetch: allocated %llu MiB, receiving UDP\n",
               static_cast<unsigned long long>(size >> 20));
  std::fflush(stderr);
  const double t0 = now_ms();
  uint64_t got_bytes = 0, last = 0, have = 0;
  uint8_t pkt[1500];
  while (have < blocks) {
    const ssize_t n = ::recvfrom(ufd, pkt, sizeof(pkt), 0, nullptr, nullptr);
    if (n < 0) {
      if (errno == EINTR) continue;
      break;
    }
    if (n < 8) continue;
    uint32_t idx = 0, magic = 0;
    std::memcpy(&idx, pkt, 4);
    std::memcpy(&magic, pkt + 4, 4);
    if (magic != 0x47475546u || idx >= blocks) continue;
    if (got[idx >> 3] & (1u << (idx & 7))) continue;
    const uint64_t off = static_cast<uint64_t>(idx) * chunk;
    const size_t len = static_cast<size_t>(std::min<uint64_t>(chunk, size - off));
    if (static_cast<size_t>(n) < 8 + len) continue;
    std::memcpy(data + off, pkt + 8, len);
    got[idx >> 3] |= static_cast<uint8_t>(1u << (idx & 7));
    have++;
    got_bytes += len;
    if (got_bytes - last >= (64ull << 20) || have == blocks) {
      const double dt = now_ms() - t0;
      std::printf("fetch: %llu / %llu MiB in %.1f s (%.1f MiB/s)\n",
                  static_cast<unsigned long long>(got_bytes >> 20),
                  static_cast<unsigned long long>(size >> 20),
                  dt / 1000.0,
                  dt > 0.0 ? (static_cast<double>(got_bytes) / 1048576.0) / (dt / 1000.0) : 0.0);
      std::fflush(stdout);
      last = got_bytes;
    }
  }
  ::close(ufd);
  if (have != blocks) {
    std::fprintf(stderr, "kllm: fetch missing %llu/%llu blocks\n",
                 static_cast<unsigned long long>(blocks - have),
                 static_cast<unsigned long long>(blocks));
    std::free(data);
    return nullptr;
  }
  *out_size = size;
  return data;
}
#endif  // !defined(__ewokos__)

struct LegacyOptions {
  uint64_t cache_bytes = 4ull << 30;
  std::string pool_config;
  std::string pack_path;
  uint32_t kv_pool_blocks = 8192;
#if defined(__ewokos__)
  // EwokOS sdfsd serialises NVMe commands behind one BSP lock; a few workers
  // hide the VFS/ext3 round trip without piling up on that lock.
  int prefetch_depth = 4;
#else
  int prefetch_depth = 32;
#endif
  bool preload = false;
  bool profile = false;
  bool host_route = false;
};

int run_qwen4(const std::vector<std::string>& shards, const Tokenizer& tk,
              std::string prompt, const std::string& system_prompt, bool raw,
              int max_tokens, uint32_t ctx, bool ignore_eos, bool show_tokens, bool quiet,
              const SamplerConfig& scfg, const std::string& backend_name,
              const std::string& cubin_path, const LegacyOptions& lopt) {
  std::printf("loading %s ...\n", shards[0].c_str());
  std::fflush(stdout);
  const double t_load = now_ms();

  EngineOptions eopt;
  eopt.n_ctx = ctx;
  eopt.expert_cache_bytes = lopt.cache_bytes;
  eopt.pool_config_path = lopt.pool_config;
  eopt.expert_pack_path = lopt.pack_path;
  eopt.kv_pool_blocks = lopt.kv_pool_blocks;
  eopt.prefetch_depth = lopt.prefetch_depth;
  eopt.preload_experts = lopt.preload;
  eopt.profile = lopt.profile;
  eopt.device_route_off = true;
  if (const char* v = std::getenv("KLLM_PREWARM_DEPTH")) eopt.prewarm_depth = std::atoi(v);
  if (const char* v = std::getenv("KLLM_PREWARM_MIN_PROB")) eopt.prewarm_min_prob = std::atof(v);
  if (const char* te = std::getenv("KLLM_TRACE")) {
    if (*te && std::strcmp(te, "0") != 0) {
      eopt.trace = [](uint32_t il, const char* tag, const float* v, size_t n) {
        double sum = 0.0, sq = 0.0;
        float mn = v[0], mx = v[0];
        for (size_t i = 0; i < n; ++i) {
          const double d = v[i];
          sum += d;
          sq += d * d;
          if (v[i] < mn) mn = v[i];
          if (v[i] > mx) mx = v[i];
        }
        std::fprintf(stderr, "TRACE il=%u %s n=%zu sum=%.7g sq=%.7g min=%.7g max=%.7g v0=%.7g v1=%.7g v2=%.7g v3=%.7g\n",
                     il, tag, n, sum, sq, mn, mx,
                     n > 0 ? (double)v[0] : 0.0, n > 1 ? (double)v[1] : 0.0,
                     n > 2 ? (double)v[2] : 0.0, n > 3 ? (double)v[3] : 0.0);
      };
    }
  }

  std::unique_ptr<Backend> be;
  if (backend_name == "kuda") be = make_kuda_backend(cubin_path.c_str());
  else if (backend_name == "musa") be = make_musa_backend();
  else be = make_cpu_backend();
  if (!be) {
    std::fprintf(stderr, "kllm: backend '%s' unavailable\n", backend_name.c_str());
    return 1;
  }

  if (be->supports_shared_pool()) eopt.pool_slot_bytes = 64ull << 20;
  const double t_eng = now_ms();
  Engine engine(shards, eopt);
  const auto m0 = engine.memory();
  std::printf("model: qwen4exp %u layers, embd %u, hc %u, vocab %u, ctx %u | "
              "resident %.3f GiB excl %.3f GiB, pool %.3f GiB, kv %.3f GiB\n",
              engine.n_layer(), engine.n_embd(), engine.hc(), engine.n_vocab(), engine.n_ctx(),
              m0.resident_bytes / 1073741824.0, m0.expert_bytes / 1073741824.0,
              m0.pool_capacity_bytes / 1073741824.0, m0.kv_bytes / 1073741824.0);
  std::printf("device: %s\n", be->describe().c_str());
  {
    uint64_t free_b = 0, total_b = 0;
    be->memory_info(&free_b, &total_b);
    if (total_b) {
      std::printf("memory: %.1f / %.1f MiB free\n", free_b / 1048576.0, total_b / 1048576.0);
    }
  }
  std::printf("engine opened in %.1f ms\n", now_ms() - t_eng);
  std::fflush(stdout);

  engine.pin_expert_storage(*be);
  if (lopt.preload) {
    const double p0 = now_ms();
    const uint64_t placed = engine.preload_experts();
    std::printf("preloaded %llu experts in %.1f ms\n",
                static_cast<unsigned long long>(placed), now_ms() - p0);
    engine.build_route_table(*be);
  }
  std::printf("ready in %.1f ms (device router %s)\n", now_ms() - t_load,
              engine.device_routed() ? "on" : "off");
  std::fflush(stdout);

  if (prompt.empty()) {
    char buf[4096];
    std::printf("> ");
    std::fflush(stdout);
    if (!std::fgets(buf, sizeof(buf), stdin)) return 0;
    size_t n = std::strlen(buf);
    while (n > 0 && (buf[n - 1] == '\n' || buf[n - 1] == '\r')) buf[--n] = 0;
    prompt = buf;
  }

  std::string text;
  if (raw) {
    text = prompt;
  } else {
    text = render_prompt(ModelArch::Qwen3, tk, system_prompt, prompt);
  }
  std::vector<uint32_t> ids = tk.encode(text);
  if (ids.empty()) {
    std::fprintf(stderr, "kllm: prompt produced no tokens\n");
    return 2;
  }
  if (ids.size() + static_cast<size_t>(max_tokens) + 1 > engine.n_ctx()) {
    std::fprintf(stderr, "kllm: prompt (%zu tokens) + %d exceeds ctx %u\n", ids.size(),
                 max_tokens, engine.n_ctx());
    return 2;
  }
  if (show_tokens) {
    std::printf("[%zu prompt tokens]", ids.size());
    for (uint32_t id : ids) std::printf(" %u", id);
    std::printf("\n");
  }
  std::printf("prompt tokens: %zu\n", ids.size());
  std::fflush(stdout);

  const std::vector<uint32_t> stops = find_stop_ids(tk);
  const bool greedy = scfg.temp == 0.0f;
  Sampler sampler(scfg);
  std::vector<float> logits(engine.n_vocab());
  std::vector<uint32_t> history;
  history.reserve(ids.size() + static_cast<size_t>(max_tokens));

  const double t_pre0 = now_ms();
  for (size_t i = 0; i < ids.size(); ++i) {
    const bool last = i + 1 == ids.size();
    engine.set_head_enabled(last);
    engine.decode(*be, ids[i], last ? logits.data() : nullptr);
    history.push_back(ids[i]);
  }
  engine.set_head_enabled(true);
  uint32_t next = greedy ? argmax_host(logits.data(), engine.n_vocab())
                         : sampler.sample(logits.data(), engine.n_vocab(), history);
  const double prefill_ms = now_ms() - t_pre0;

  const EngineStats st_pre = engine.stats();
  std::vector<uint32_t> out_ids;
  const double t_dec0 = now_ms();
  for (int step = 0; step < max_tokens; ++step) {
    if (!ignore_eos && is_stop(next, stops)) break;
    out_ids.push_back(next);
    history.push_back(next);
    if (!quiet) {
      std::vector<uint32_t> one;
      one.push_back(next);
      const std::string piece = tk.decode(one);
      std::fputs(piece.c_str(), stdout);
      std::fflush(stdout);
    }
    if (step + 1 >= max_tokens) break;
    if (engine.pos() + 1 >= engine.n_ctx()) break;
    engine.decode(*be, next, logits.data());
    next = greedy ? argmax_host(logits.data(), engine.n_vocab())
                  : sampler.sample(logits.data(), engine.n_vocab(), history);
  }
  const double decode_ms = now_ms() - t_dec0;
  if (!quiet) std::printf("\n");
  if (quiet) {
    const std::string reply = tk.decode(out_ids);
    std::printf("%s\n", reply.c_str());
  }
  const double pre_tps = prefill_ms > 0.0
                             ? static_cast<double>(ids.size()) * 1000.0 / prefill_ms
                             : 0.0;
  const size_t dec_tokens = out_ids.empty() ? 0 : out_ids.size() - 1;
  const double dec_tps = decode_ms > 0.0
                             ? static_cast<double>(dec_tokens) * 1000.0 / decode_ms
                             : 0.0;
  std::printf("prefill: %zu tokens in %.1f ms (%.2f tok/s)\n", ids.size(), prefill_ms, pre_tps);
  std::printf("decode: %zu tokens in %.1f ms (%.2f tok/s, %.2f ms/token)\n", dec_tokens,
              decode_ms, dec_tps, dec_tokens == 0 ? 0.0 : decode_ms / dec_tokens);
  const EngineStats st = engine.stats();
  const MemoryReport m = engine.memory();
  std::printf("mem: res %.3f pool %.3f/%.3f kv %.3f rec %.3f work %.3f uploaded %.3f GiB | "
              "expert hits %llu misses %llu evict %llu rej %llu\n",
              m.resident_bytes / 1073741824.0, m.pool_used_bytes / 1073741824.0,
              m.pool_capacity_bytes / 1073741824.0, m.kv_bytes / 1073741824.0,
              m.recurrent_bytes / 1073741824.0, m.work_bytes / 1073741824.0,
              (m.uploaded_bytes + m.expert_device_bytes) / 1073741824.0,
              static_cast<unsigned long long>(st.expert_hits),
              static_cast<unsigned long long>(st.expert_misses),
              static_cast<unsigned long long>(st.pool.evictions),
              static_cast<unsigned long long>(st.pool.rejected));
  if (st.kv_faults || st.kv_evictions) {
    std::printf("kv paging: %llu faults %llu evictions\n",
                static_cast<unsigned long long>(st.kv_faults),
                static_cast<unsigned long long>(st.kv_evictions));
  }
  if (lopt.profile) {
    std::printf("attn delta: proj %.3f wait %.3f idx %.3f gqa %.3f\n",
                st.attn_proj_seconds - st_pre.attn_proj_seconds,
                st.attn_wait_seconds - st_pre.attn_wait_seconds,
                st.attn_idx_seconds - st_pre.attn_idx_seconds,
                st.attn_gqa_seconds - st_pre.attn_gqa_seconds);
    std::printf("prof delta: mix %.3f dn %.3f attn %.3f router %.3f moe %.3f head %.3f\n",
                st.prof_mix_seconds - st_pre.prof_mix_seconds,
                st.prof_dn_seconds - st_pre.prof_dn_seconds,
                st.prof_attn_seconds - st_pre.prof_attn_seconds,
                st.prof_router_seconds - st_pre.prof_router_seconds,
                st.prof_moe_seconds - st_pre.prof_moe_seconds,
                st.prof_head_seconds - st_pre.prof_head_seconds);
    std::printf("prefetch delta: bytes %.3f GiB io %.3f busy %.3f\n",
                (st.prefetch.bytes - st_pre.prefetch.bytes) / 1073741824.0,
                st.prefetch.io_seconds - st_pre.prefetch.io_seconds,
                st.prefetch.busy_seconds - st_pre.prefetch.busy_seconds);
    std::printf("phase: ple %.3f mix %.3f dn %.3f attn %.3f route %.3f moe %.3f head %.3f gather %.3f\n",
                st.ple_seconds, st.mix_seconds, st.dn_seconds, st.attn_layer_seconds,
                st.route_seconds, st.moe_seconds, st.head_seconds, st.gather_seconds);
    std::printf("prof: mix %.3f dn %.3f attn %.3f router %.3f moe %.3f head %.3f\n",
                st.prof_mix_seconds, st.prof_dn_seconds, st.prof_attn_seconds,
                st.prof_router_seconds, st.prof_moe_seconds, st.prof_head_seconds);
    std::printf("prefetch: jobs %llu bytes %.3f GiB io %.3f busy %.3f | tokens %llu decode_s %.3f\n",
                static_cast<unsigned long long>(st.prefetch.jobs),
                st.prefetch.bytes / 1073741824.0, st.prefetch.io_seconds,
                st.prefetch.busy_seconds, static_cast<unsigned long long>(st.tokens),
                st.decode_seconds);
    std::printf("decode delta: wall %.3f ple %.3f mix %.3f dn %.3f attn %.3f route %.3f moe %.3f head %.3f gather %.3f | pj %llu pbusy %.3f\n",
                decode_ms / 1000.0,
                st.ple_seconds - st_pre.ple_seconds,
                st.mix_seconds - st_pre.mix_seconds,
                st.dn_seconds - st_pre.dn_seconds,
                st.attn_layer_seconds - st_pre.attn_layer_seconds,
                st.route_seconds - st_pre.route_seconds,
                st.moe_seconds - st_pre.moe_seconds,
                st.head_seconds - st_pre.head_seconds,
                st.gather_seconds - st_pre.gather_seconds,
                static_cast<unsigned long long>(st.prefetch.jobs - st_pre.prefetch.jobs),
                st.prefetch.busy_seconds - st_pre.prefetch.busy_seconds);
  }
  engine.unpin_expert_storage(*be);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_path;
  std::string fetch_addr;
  std::string prompt;
  std::string cubin_path = "/models/kllm_ops.cubin";
  std::string backend_name = "kuda";
  std::string system_prompt = "You are a helpful assistant.";
  int max_tokens = 64;
  uint32_t ctx = 2048;
  bool ctx_set = false;
  bool raw = false;
  bool ignore_eos = false;
  bool show_tokens = false;
  bool quiet = false;
  std::vector<std::string> extra_shards;
  int64_t cache_mb = -1;
  std::string pool_config;
  std::string pack_path;
  int64_t kv_pool_blocks = -1;
#if defined(__ewokos__)
  // EwokOS sdfsd serialises NVMe commands behind one BSP lock; a few workers
  // hide the VFS/ext3 round trip without piling up on that lock.
  int prefetch_depth = 4;
#else
  int prefetch_depth = 32;
#endif
  bool preload = false;
  bool profile = false;
  bool host_route = false;
  if (const char* e = std::getenv("KLLM_PLE_SHARD")) {
    if (*e) extra_shards.push_back(e);
  }
  if (const char* e = std::getenv("KLLM_SHARD")) {
    if (*e) extra_shards.push_back(e);
  }
  if (const char* e = std::getenv("KLLM_CACHE_MB")) {
    if (*e) cache_mb = std::strtoll(e, nullptr, 10);
  }
  if (const char* e = std::getenv("KLLM_KV_POOL_BLOCKS")) {
    if (*e) kv_pool_blocks = std::strtoll(e, nullptr, 10);
  }
  if (const char* e = std::getenv("KLLM_PACK")) {
    if (*e) pack_path = e;
  }
  if (const char* e = std::getenv("KLLM_CTX")) {
    if (*e) {
      ctx = static_cast<uint32_t>(std::strtoul(e, nullptr, 10));
      ctx_set = true;
    }
  }
  SamplerConfig scfg;
  scfg.temp = 0.0f;
  scfg.top_p = 0.9f;
  scfg.top_k = 0;
  scfg.seed = 0;

  if (argc >= 2 && std::string(argv[1]) == "matvec") {
    const std::string ty = argc > 2 ? argv[2] : "q4";
    const uint64_t rows = argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 32768;
    const uint64_t cols = argc > 4 ? std::strtoull(argv[4], nullptr, 10) : 4096;
    const int reps = argc > 5 ? std::atoi(argv[5]) : 3;
    const int th = argc > 6 ? std::atoi(argv[6]) : 0;
    if (th > 0) set_cpu_matvec_threads(th);
    const GGMLType type = (ty == "q6") ? GGMLType::Q6_K : GGMLType::Q4_K;
    const uint64_t rbytes = (cols / 256) * (type == GGMLType::Q4_K ? 144 : 210);
    uint8_t* w = static_cast<uint8_t*>(std::malloc(rows * rbytes));
    float* x = static_cast<float*>(std::malloc(cols * sizeof(float)));
    float* y = static_cast<float*>(std::malloc(rows * sizeof(float)));
    if (!w || !x || !y) {
      std::fprintf(stderr, "matvec: alloc failed\n");
      return 1;
    }
    std::memset(w, 0x11, rows * rbytes);
    for (uint64_t i = 0; i < cols; ++i) x[i] = 0.01f * static_cast<float>((i % 13) - 6);
    matvec_quant(type, w, x, y, rows, cols);
    const double t0 = now_ms();
    for (int r = 0; r < reps; ++r)
      matvec_quant(type, w, x, y, rows, cols);
    const double dt = now_ms() - t0;
    const double bytes = static_cast<double>(rows) * rbytes * reps;
    std::fprintf(stderr, "matvec %s %llux%llu x%d in %.2f ms, %.1f GB/s\n",
                 ty.c_str(), (unsigned long long)rows,
                 (unsigned long long)cols, reps, dt, bytes / 1e6 / dt);
    std::free(w); std::free(x); std::free(y);
    return 0;
  }
  if (argc >= 2 && std::string(argv[1]) == "membw") {
    uint64_t mb = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 512;
    int th = argc > 3 ? std::atoi(argv[3]) : 0;
    if (th > 0) set_cpu_matvec_threads(th);
    cpu_membw_probe(mb << 20, 3);
    return 0;
  }
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> const char* { return i + 1 < argc ? argv[++i] : ""; };
    if (a == "--model") model_path = next();
    else if (a == "--fetch") fetch_addr = next();
    else if (a == "--prompt" || a == "-p") prompt = next();
    else if (a == "--tokens" || a == "-n") max_tokens = std::atoi(next());
    else if (a == "--ctx") {
      ctx = static_cast<uint32_t>(std::strtoul(next(), nullptr, 10));
      ctx_set = true;
    }
    else if (a == "--temp") scfg.temp = std::strtof(next(), nullptr);
    else if (a == "--top-p") scfg.top_p = std::strtof(next(), nullptr);
    else if (a == "--top-k") scfg.top_k = static_cast<uint32_t>(std::strtoul(next(), nullptr, 10));
    else if (a == "--seed") scfg.seed = std::strtoull(next(), nullptr, 10);
    else if (a == "--system") system_prompt = next();
    else if (a == "--cubin") cubin_path = next();
    else if (a == "--backend") backend_name = next();
    else if (a == "--threads" || a == "-t") {
      const int v = std::atoi(next());
      if (v > 0) set_cpu_matvec_threads(v);
    }
    else if (a == "--shard" || a == "--ple-shard") extra_shards.push_back(next());
    else if (a == "--cache-mb") cache_mb = std::strtoll(next(), nullptr, 10);
    else if (a == "--pool-config") pool_config = next();
    else if (a == "--pack") pack_path = next();
    else if (a == "--kv-pool-blocks") {
      kv_pool_blocks = std::strtoll(next(), nullptr, 10);
    }
    else if (a == "--prefetch") prefetch_depth = std::atoi(next());
    else if (a == "--preload") preload = true;
    else if (a == "--no-preload") preload = false;
    else if (a == "--profile" || a == "-P") { profile = true; set_cpu_matvec_profile(true); }
    else if (a == "--host-route") host_route = true;
    else if (a == "--raw") raw = true;
    else if (a == "--ignore-eos") ignore_eos = true;
    else if (a == "--show-tokens") show_tokens = true;
    else if (a == "--quiet") quiet = true;
    else if (a == "-h" || a == "--help") {
      std::printf("usage: kllm <model.gguf> [--prompt TEXT] [--tokens N] [--ctx N] "
                  "[--temp F] [--top-p F] [--top-k N] [--seed N] [--raw] "
                  "[--ignore-eos] [--cubin PATH] [--backend kuda|cpu] [--fetch HOST:PORT]\n"
                  "       qwen4exp: [--shard PATH] [--pool-config PATH] [--cache-mb N] "
                  "[--kv-pool-blocks N] [--pack PATH] [--preload] [--prefetch N]\n");
      return 0;
    } else if (!a.empty() && a[0] != '-') {
      if (model_path.empty()) model_path = a;
      else {
        std::fprintf(stderr, "unexpected argument %s\n", a.c_str());
        return 2;
      }
    } else {
      std::fprintf(stderr, "unknown argument %s\n", a.c_str());
      return 2;
    }
  }
#if !defined(__ewokos__)
  std::unique_ptr<uint8_t, void (*)(void*)> fetched(static_cast<uint8_t*>(nullptr), &std::free);
  if (!fetch_addr.empty()) {
    if (!model_path.empty()) {
      std::fprintf(stderr, "kllm: use either a model path or --fetch\n");
      return 2;
    }
    uint64_t fetched_size = 0;
    uint8_t* buf = fetch_model_to_memory(fetch_addr, &fetched_size);
    if (buf == nullptr) return 1;
    fetched.reset(buf);
    static const char kMemModel[] = "mem://model.gguf";
    register_memory_file(kMemModel, buf, fetched_size);
    model_path = kMemModel;
  }
#else
  if (!fetch_addr.empty()) {
    std::fprintf(stderr, "kllm: --fetch is not supported on EwokOS\n");
    return 2;
  }
#endif

  if (model_path.empty()) {
    std::fprintf(stderr, "kllm: model path required (pass it as the first argument or --model)\n");
    return 2;
  }

  std::vector<std::string> shards;
  shards.push_back(model_path);
  for (const std::string& s : extra_shards) shards.push_back(s);

  const Tokenizer tk = Tokenizer::load(shards);
  std::string arch;
  {
    const GGUFSet peek = GGUFSet::open(shards);
    arch = peek.meta_str("general.architecture", "");
  }
  if (arch == "qwen4exp") {
    if (extra_shards.empty()) {
      const size_t slash = model_path.find_last_of('/');
      const std::string dir = slash == std::string::npos ? std::string() : model_path.substr(0, slash + 1);
      const std::string base = slash == std::string::npos ? model_path : model_path.substr(slash + 1);
      const std::string cand = dir + "ngram-" + base;
      if (file_exists(cand)) {
        shards.push_back(cand);
      } else {
        const std::string tag = "-00001-of-00002.gguf";
        const size_t at = base.rfind(tag);
        if (at != std::string::npos) {
          const std::string alt = dir + base.substr(0, at) + "-00002-of-00002.gguf";
          if (file_exists(alt)) shards.push_back(alt);
        }
      }
    }
    if (!ctx_set) ctx = 8192;
    if (kv_pool_blocks < 0) kv_pool_blocks = 8192;
    LegacyOptions lopt;
    if (cache_mb >= 0) lopt.cache_bytes = static_cast<uint64_t>(cache_mb) << 20;
    lopt.pool_config = pool_config;
    lopt.pack_path = pack_path;
    lopt.kv_pool_blocks = static_cast<uint32_t>(kv_pool_blocks);
    lopt.prefetch_depth = prefetch_depth;
    lopt.preload = preload;
    lopt.profile = profile;
    lopt.host_route = host_route;
    return run_qwen4(shards, tk, prompt, system_prompt, raw, max_tokens, ctx, ignore_eos,
                     show_tokens, quiet, scfg, backend_name, cubin_path, lopt);
  }

  std::printf("loading %s ...\n", model_path.c_str());
  std::fflush(stdout);
  const double t_load = now_ms();
  DenseOptions dopt;
  dopt.n_ctx = ctx;
  std::unique_ptr<Backend> be;
  DenseEngine engine(shards, dopt);
  const DenseConfig& cfg = engine.config();
  std::printf("model: %u layers, embd %u, heads %u/%u x %u, ff %u, vocab %u, ctx %u, "
              "tied_head %d, rope %s\n",
              cfg.n_layer, cfg.n_embd, cfg.n_head, cfg.n_head_kv, cfg.head_dim, cfg.n_ff,
              cfg.n_vocab, cfg.n_ctx, (int)cfg.tied_output,
              cfg.has_rope_freqs ? "scaled" : "plain");

  if (backend_name == "kuda") be = make_kuda_backend(cubin_path.c_str());
  else if (backend_name == "musa") be = make_musa_backend();
  else be = make_cpu_backend();
  if (!be) {
    std::fprintf(stderr, "kllm: backend '%s' unavailable\n", backend_name.c_str());
    return 1;
  }
  std::printf("device: %s\n", be->describe().c_str());
  {
    uint64_t free_b = 0, total_b = 0;
    be->memory_info(&free_b, &total_b);
    if (total_b) {
      std::printf("memory: %.1f / %.1f MiB free\n", free_b / 1048576.0, total_b / 1048576.0);
    }
  }

  const double t_up = now_ms();
  engine.preload(*be);
  std::printf("uploaded %.3f GiB in %llu tensors (%.1f ms)\n",
              engine.uploaded_bytes() / 1073741824.0,
              static_cast<unsigned long long>(engine.uploaded_tensors()), now_ms() - t_up);
  std::printf("ready in %.1f ms\n", now_ms() - t_load);
  std::fflush(stdout);

  if (const char* ab = std::getenv("KLLM_AB")) {
    static const char* kVars[] = {
      "KLLM_NO_SPLIT","KLLM_GATE_STD","KLLM_GATE_SEP","KLLM_GATE_2P",
      "KLLM_GATE_SEQ","KLLM_GATE_SEQ2","KLLM_GATE_FUSE2","KLLM_UPFUSE",
      "KLLM_QKV_CFG","KLLM_QKV3P","KLLM_QKV3P_GEOM","KLLM_QKV_SEP",
      "KLLM_NO_FUSED3","KLLM_NO_ROPEQK","KLLM_ROPE_CS","KLLM_ATTN2P",
      "KLLM_RMS_BLK","KLLM_Q6M_CFG","KLLM_Q4M_CFG","KLLM_Q6RES_CFG",
      "KLLM_Q6SHX","KLLM_Q6SHX64","KLLM_Q6R2","KLLM_Q6NOX","KLLM_Q6LD",
      "KLLM_NO_LAYERS","KLLM_NO_HEAD","KLLM_REPEAT_HEAD","KLLM_REPEAT_QKV",
      "KLLM_REPEAT_GATE","KLLM_SKIP_QKV","KLLM_SKIP_QK","KLLM_SKIP_ATTN",
      "KLLM_SKIP_O","KLLM_SKIP_GATE","KLLM_SKIP_DOWN","KLLM_SKIP_VQ6",
      "KLLM_PACK16_GEN","KLLM_PACK16_I16","KLLM_PACK16_I1664","KLLM_RES_SHX",
      "KLLM_BW_PROBE","KLLM_BW_BYTES","KLLM_BW_REPS","KLLM_FUSED_LLAMA",
      "KLLM_HEAD16_OFF","KLLM_V6_SEP","KLLM_ONE_DB","KLLM_FUSED_BACK","KLLM_FLUSH_MODE",
      "KLLM_GATE_GRID","KLLM_ORDER_MODE","KLLM_NO_FLUSH","KLLM_DISP_CTRL",
      "KLLM_FUSED_OG","KLLM_FUSED_OFF","KLLM_HEAD_CFG","KLLM_NO_SHADOW","KLLM_OG_CFG","KLLM_OG_NOBAR","KLLM_HEAD_V","KLLM_Q6RES_V","KLLM_ATTN_O_OFF","KLLM_AOF_BLK","KLLM_RES_CFG","KLLM_Q6RES_HW","KLLM_SKIP_Q6DOWN","KLLM_SKIP_Q4DOWN","KLLM_DUMMY_REPS","KLLM_GATE_DOWN","KLLM_ATTN32","KLLM_Q4RES2","KLLM_SKIP_QKV_V6","KLLM_SKIP_QKV_V4","KLLM_GATE_BLK","KLLM_ATTN_O_ON",
    };
    std::string spec(ab);
    setenv("KLLM_DYN_ENV", "1", 1);
    {
      std::vector<uint32_t> wid(240);
      for (const char* v : kVars) unsetenv(v);
      engine.reset();
      engine.decode_argmax_batch(*be, 128000, 240, wid.data());
      be->synchronize();
    }
    size_t pos = 0;
    while (pos <= spec.size()) {
      size_t semi = spec.find(';', pos);
      std::string cfg = spec.substr(pos, semi == std::string::npos ? std::string::npos : semi - pos);
      for (const char* v : kVars) unsetenv(v);
      size_t cp = 0;
      while (cp < cfg.size()) {
        size_t cm = cfg.find(',', cp);
        std::string tok = cfg.substr(cp, cm == std::string::npos ? std::string::npos : cm - cp);
        size_t eq = tok.find('=');
        if (eq != std::string::npos)
          setenv(tok.substr(0, eq).c_str(), tok.substr(eq + 1).c_str(), 1);
        if (cm == std::string::npos) break;
        cp = cm + 1;
      }
      engine.reset();
      std::vector<uint32_t> ids(120);
      uint32_t t = 128000;
      for (int w = 0; w < 3; ++w) t = engine.decode_argmax(*be, t);
      engine.reset();
      be->synchronize();
      const double t0 = now_ms();
      engine.decode_argmax_batch(*be, 128000, 120, ids.data());
      be->synchronize();
      const double dt = now_ms() - t0;
      std::printf("AB %-42s %.3f ms/tok %.2f tok/s\n", cfg.c_str(), dt / 120.0,
                  120000.0 / dt);
      std::fflush(stdout);
      if (semi == std::string::npos) break;
      pos = semi + 1;
    }
    return 0;
  }
  if (prompt.empty()) {
    char buf[4096];
    std::printf("> ");
    std::fflush(stdout);
    if (!std::fgets(buf, sizeof(buf), stdin)) return 0;
    size_t n = std::strlen(buf);
    while (n > 0 && (buf[n - 1] == '\n' || buf[n - 1] == '\r')) buf[--n] = 0;
    prompt = buf;
  }

  std::string text;
  if (raw) {
    text = prompt;
  } else {
    text = render_prompt(cfg.arch, tk, system_prompt, prompt);
  }
  std::vector<uint32_t> ids = tk.encode(text);
  if (ids.empty()) {
    std::fprintf(stderr, "kllm: prompt produced no tokens\n");
    return 2;
  }
  if (ids.size() + static_cast<size_t>(max_tokens) + 1 > cfg.n_ctx) {
    std::fprintf(stderr, "kllm: prompt (%zu tokens) + %d exceeds ctx %u\n", ids.size(),
                 max_tokens, cfg.n_ctx);
    return 2;
  }
  if (show_tokens) {
    std::printf("[%zu prompt tokens]", ids.size());
    for (uint32_t id : ids) std::printf(" %u", id);
    std::printf("\n");
  }
  std::printf("prompt tokens: %zu\n", ids.size());
  std::fflush(stdout);

  const std::vector<uint32_t> stops = find_stop_ids(tk);
  const bool greedy = scfg.temp == 0.0f;
  Sampler sampler(scfg);
  std::vector<float> logits(cfg.n_vocab);
  std::vector<uint32_t> history;
  history.reserve(ids.size() + static_cast<size_t>(max_tokens));

  if (const char* w = std::getenv("KLLM_WARMUP")) {
    const int wn = std::atoi(w);
    if (wn > 0 && greedy) {
      const double tw = now_ms();
      uint32_t wt = ids.back();
      bool wpref = ids.size() >= 2 &&
                   engine.prefill_argmax(*be, ids.data(), static_cast<uint32_t>(ids.size()), &wt);
      if (!wpref) {
        for (size_t i = 0; i + 1 < ids.size(); ++i)
          engine.decode(*be, ids[i], nullptr);
        wt = engine.decode_argmax(*be, ids.back());
      }
      for (int i = 0; i < wn; ++i) wt = engine.decode_argmax(*be, wt);
      engine.reset();
      be->synchronize();
      std::fprintf(stderr, "warmup: prefill + %d decode tokens in %.1f ms\n",
                   wn, now_ms() - tw);
    }
  }
  // Prefill: every token except the last runs with the head skipped.
  const double t_pre0 = now_ms();
  uint32_t next = 0;
  bool fast_pref = false;
  if (greedy && ids.size() >= 2) {
    if (engine.prefill_argmax(*be, ids.data(), static_cast<uint32_t>(ids.size()), &next)) {
      for (uint32_t id : ids) history.push_back(id);
      fast_pref = true;
    }
  }
  if (!fast_pref) {
    for (size_t i = 0; i + 1 < ids.size(); ++i) {
      engine.decode(*be, ids[i], nullptr);
      history.push_back(ids[i]);
    }
    if (greedy) {
      next = engine.decode_argmax(*be, ids.back());
    } else {
      engine.decode(*be, ids.back(), logits.data());
      next = sampler.sample(logits.data(), cfg.n_vocab, history);
    }
    history.push_back(ids.back());
  }
  const double prefill_ms = now_ms() - t_pre0;

  std::vector<uint32_t> out_ids;
  const double t_dec0 = now_ms();
  double decode_ms = 0.0;
  bool batched = false;
  if (greedy && quiet && ignore_eos && max_tokens > 1 && ids.size() + 2 <= cfg.n_ctx) {
    out_ids.push_back(next);
    history.push_back(next);
    uint32_t remain = static_cast<uint32_t>(max_tokens - 1);
    const uint32_t ctx_left = cfg.n_ctx - static_cast<uint32_t>(ids.size()) - 1u;
    if (remain > ctx_left) remain = ctx_left;
    if (remain == 0) {
      batched = true;
    } else {
      std::vector<uint32_t> chain(remain);
      if (engine.decode_argmax_batch(*be, next, remain, chain.data())) {
        for (uint32_t id : chain) {
          out_ids.push_back(id);
          history.push_back(id);
        }
        batched = true;
      } else {
        out_ids.clear();
        history.pop_back();
      }
    }
  }
  if (!batched) {
    for (int step = 0; step < max_tokens; ++step) {
      if (!ignore_eos && is_stop(next, stops)) break;
      out_ids.push_back(next);
      history.push_back(next);
      if (!quiet) {
        std::vector<uint32_t> one;
        one.push_back(next);
        const std::string piece = tk.decode(one);
        std::fputs(piece.c_str(), stdout);
        std::fflush(stdout);
      }
      if (step + 1 >= max_tokens) break;
      if (engine.pos() + 2 > cfg.n_ctx) break;
      if (greedy) {
        next = engine.decode_argmax(*be, next);
      } else {
        engine.decode(*be, next, logits.data());
        next = sampler.sample(logits.data(), cfg.n_vocab, history);
      }
    }
  }
  decode_ms = now_ms() - t_dec0;
  if (!quiet) std::printf("\n");
  if (quiet) {
    const std::string reply = tk.decode(out_ids);
    std::printf("%s\n", reply.c_str());
  }
  const double pre_tps = prefill_ms > 0.0
                             ? static_cast<double>(ids.size()) * 1000.0 / prefill_ms
                             : 0.0;
  const double dec_tps = decode_ms > 0.0
                             ? static_cast<double>(out_ids.size()) * 1000.0 / decode_ms
                             : 0.0;
  std::printf("prefill: %zu tokens in %.1f ms (%.2f tok/s)\n", ids.size(), prefill_ms, pre_tps);
  std::printf("decode: %zu tokens in %.1f ms (%.2f tok/s, %.2f ms/token)\n", out_ids.size(),
              decode_ms, dec_tps, out_ids.empty() ? 0.0 : decode_ms / out_ids.size());
  cpu_matvec_print_profile();
  return 0;
}

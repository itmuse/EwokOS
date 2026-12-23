#include "kllm/tokenizer.hpp"
#include "kllm/gguf.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>
#include <stdexcept>

namespace kllm {

namespace {

// ---------------------------------------------------------------------------
// GGUF header reader. Unlike GGUFShard this can step over a value without
// materialising it, which is what makes a header-only pass over a 13 GB shard
// cheap enough to run from a CLI.
// ---------------------------------------------------------------------------

struct Hdr {
  std::string path;
  int fd = -1;
  const uint8_t* mem = nullptr;
  uint64_t mem_size = 0;
  uint64_t mem_pos = 0;
  unsigned char buf[65536];
  size_t pos = 0, len = 0;
  bool bad = false;

  explicit Hdr(const std::string& p) : path(p) {
    if (lookup_memory_file(p, &mem, &mem_size)) return;
    fd = ::open(p.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("cannot open GGUF: " + p);
  }
  ~Hdr() {
    if (fd >= 0) ::close(fd);
  }
  Hdr(const Hdr&) = delete;
  Hdr& operator=(const Hdr&) = delete;

  void refill() {
    pos = 0;
    len = 0;
    while (len == 0) {
      const ssize_t n = ::read(fd, buf, sizeof(buf));
      if (n <= 0) {
        bad = true;
        return;
      }
      len = static_cast<size_t>(n);
    }
  }

  bool ok() const { return !bad; }

  void read_raw(char* dst, size_t n) {
    if (mem != nullptr) {
      if (n > mem_size - mem_pos) {
        bad = true;
        return;
      }
      std::memcpy(dst, mem + mem_pos, n);
      mem_pos += n;
      return;
    }
    while (n > 0 && !bad) {
      if (pos == len) refill();
      if (bad) break;
      const size_t take = n < len - pos ? n : len - pos;
      std::memcpy(dst, buf + pos, take);
      pos += take;
      dst += take;
      n -= take;
    }
  }

  template <typename T>
  T pod() {
    T v;
    read_raw(reinterpret_cast<char*>(&v), sizeof(T));
    if (bad) throw std::runtime_error("truncated GGUF: " + path);
    return v;
  }

  std::string str() {
    const uint64_t n = pod<uint64_t>();
    std::string s(static_cast<size_t>(n), '\0');
    if (n) {
      read_raw(s.data(), static_cast<size_t>(n));
      if (bad) throw std::runtime_error("truncated GGUF string: " + path);
    }
    return s;
  }

  void skip(uint64_t n) {
    if (mem != nullptr) {
      if (n > mem_size - mem_pos) {
        bad = true;
        return;
      }
      mem_pos += n;
      return;
    }
    if (n <= len - pos) {
      pos += static_cast<size_t>(n);
      return;
    }
    n -= (len - pos);
    pos = len = 0;
    if (::lseek(fd, static_cast<off_t>(n), SEEK_CUR) < 0) bad = true;
  }
};

size_t scalar_size(uint32_t t) {
  switch (t) {
    case 0: case 1: case 7: return 1;                       // u8 i8 bool
    case 2: case 3: return 2;                              // u16 i16
    case 4: case 5: case 6: return 4;                       // u32 i32 f32
    case 10: case 11: case 12: return 8;                    // u64 i64 f64
    default: return 0;
  }
}

void skip_scalar(Hdr& h, uint32_t t) {
  if (t == 8) {  // string
    const uint64_t n = h.pod<uint64_t>();
    h.skip(n);
    return;
  }
  const size_t sz = scalar_size(t);
  if (!sz) throw std::runtime_error("unsupported GGUF value type " + std::to_string(t));
  h.skip(sz);
}

void skip_value(Hdr& h, uint32_t t) {
  if (t != 9) { skip_scalar(h, t); return; }
  const uint32_t et = h.pod<uint32_t>();
  const uint64_t n = h.pod<uint64_t>();
  if (et == 8) {
    for (uint64_t i = 0; i < n; ++i) {
      const uint64_t len = h.pod<uint64_t>();
      h.skip(len);
    }
    return;
  }
  const size_t sz = scalar_size(et);
  if (!sz) throw std::runtime_error("unsupported GGUF array element type");
  h.skip(n * sz);
}

uint64_t read_scalar_u64(Hdr& h, uint32_t t) {
  switch (t) {
    case 0: return h.pod<uint8_t>();
    case 1: return static_cast<uint64_t>(h.pod<int8_t>());
    case 2: return h.pod<uint16_t>();
    case 3: return static_cast<uint64_t>(h.pod<int16_t>());
    case 4: return h.pod<uint32_t>();
    case 5: return static_cast<uint64_t>(h.pod<int32_t>());
    case 7: return h.pod<uint8_t>() ? 1 : 0;
    case 10: return h.pod<uint64_t>();
    case 11: return static_cast<uint64_t>(h.pod<int64_t>());
    default: return 0;
  }
}

// ---------------------------------------------------------------------------
// GPT-2 byte alphabet
// ---------------------------------------------------------------------------

std::array<uint32_t, 256> g_byte_to_cp;
std::array<int, 0x310> g_cp_to_byte;  // every mapped codepoint is < 256 + 68
bool g_byte_table_ready = false;

/* GPT-2 byte<->codepoint alphabet.  It used to be filled by a namespace-scope
   ByteTable constructor, which EwokOS never runs (there is no .init_array
   pass), leaving the tables zeroed.  Initialise lazily on first use. */
void init_byte_table() {
  if (g_byte_table_ready) return;
  g_cp_to_byte.fill(-1);
  std::vector<int> bs;
  for (int b = 33; b <= 126; ++b) bs.push_back(b);
  for (int b = 161; b <= 172; ++b) bs.push_back(b);
  for (int b = 174; b <= 255; ++b) bs.push_back(b);
  std::vector<int> cs = bs;
  int n = 0;
  for (int b = 0; b < 256; ++b) {
    if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
      bs.push_back(b);
      cs.push_back(256 + n);
      ++n;
    }
  }
  for (size_t i = 0; i < bs.size(); ++i) {
    g_byte_to_cp[static_cast<size_t>(bs[i])] = static_cast<uint32_t>(cs[i]);
    g_cp_to_byte[static_cast<size_t>(cs[i])] = bs[i];
  }
  g_byte_table_ready = true;
}

void append_utf8(std::string& out, uint32_t c) {
  if (c < 0x80) {
    out += static_cast<char>(c);
  } else if (c < 0x800) {
    out += static_cast<char>(0xC0 | (c >> 6));
    out += static_cast<char>(0x80 | (c & 0x3F));
  } else if (c < 0x10000) {
    out += static_cast<char>(0xE0 | (c >> 12));
    out += static_cast<char>(0x80 | ((c >> 6) & 0x3F));
    out += static_cast<char>(0x80 | (c & 0x3F));
  } else {
    out += static_cast<char>(0xF0 | (c >> 18));
    out += static_cast<char>(0x80 | ((c >> 12) & 0x3F));
    out += static_cast<char>(0x80 | ((c >> 6) & 0x3F));
    out += static_cast<char>(0x80 | (c & 0x3F));
  }
}

struct Cp {
  uint32_t c;
  size_t off;  // byte offset in the source
  size_t len;  // byte length
};

std::vector<Cp> decode_utf8(const std::string& s) {
  std::vector<Cp> out;
  out.reserve(s.size());
  size_t i = 0;
  const size_t n = s.size();
  while (i < n) {
    const unsigned char b0 = static_cast<unsigned char>(s[i]);
    uint32_t c = b0;
    size_t len = 1;
    if (b0 >= 0xF0) {
      len = 4;
      c = b0 & 0x07u;
    } else if (b0 >= 0xE0) {
      len = 3;
      c = b0 & 0x0Fu;
    } else if (b0 >= 0xC0) {
      len = 2;
      c = b0 & 0x1Fu;
    }
    if (len > 1) {
      if (i + len > n) {  // truncated sequence: treat the lead byte alone
        c = b0;
        len = 1;
      } else {
        for (size_t k = 1; k < len; ++k) {
          c = (c << 6) | (static_cast<unsigned char>(s[i + k]) & 0x3Fu);
        }
      }
    }
    out.push_back({c, i, len});
    i += len;
  }
  return out;
}

// ---------------------------------------------------------------------------
// Unicode classes. ASCII is exact, which is what code prompts are made of; the
// non-ASCII ranges are a block-level approximation.
// ---------------------------------------------------------------------------

bool is_space_cp(uint32_t c) {
  if (c < 0x80) return c == ' ' || (c >= 0x09 && c <= 0x0D);
  return c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) ||
         c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}

bool is_letter_cp(uint32_t c) {
  if (c < 0x80) return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
  if (c == 0xAA || c == 0xB5 || c == 0xBA) return true;
  if (c < 0xC0) return false;                        // Latin-1 punctuation
  if (c <= 0x2FF) return c != 0xD7 && c != 0xF7;     // Latin-1 sup / ext-A / ext-B
  if (c <= 0x36F) return c < 0x370 || c == 0x386 || (c >= 0x388 && c <= 0x3F5);
  if (c <= 0x1FFF) return true;                      // Greek .. Greek Extended, Cyrillic, Indic
  if (c <= 0x209F) return false;                     // general punctuation, super/subscripts
  if (c <= 0x2BFF) return false;                     // currency, arrows, math, boxes
  if (c <= 0x2FFF) return true;                      // CJK radicals, Kangxi
  if (c <= 0xD7FF) return true;                      // Coptic .. Hangul
  if (c <= 0xDFFF) return false;
  if (c <= 0xFDFF) return true;                      // CJK compat, Arabic presentation
  if (c <= 0xFE6F) return false;
  if (c <= 0xFEFF) return true;                      // Arabic presentation forms-B
  if (c <= 0xFF0F) return false;                     // halfwidth/fullwidth forms
  if (c <= 0xFFEF) return true;
  if (c <= 0xFFFF) return false;
  return c <= 0x1FFFF;                              // supplementary planes
}

bool is_number_cp(uint32_t c) {
  if (c < 0x80) return c >= '0' && c <= '9';
  static const uint32_t kNd[][2] = {
      {0x660, 0x669}, {0x6F0, 0x6F9}, {0x7C0, 0x7C9}, {0x966, 0x96F},
      {0x9E6, 0x9EF}, {0xA66, 0xA6F}, {0xAE6, 0xAEF}, {0xB66, 0xB6F},
      {0xBE6, 0xBEF}, {0xC66, 0xC6F}, {0xCE6, 0xCEF}, {0xD66, 0xD6F},
      {0xDE6, 0xDEF}, {0xE50, 0xE59}, {0xED0, 0xED9}, {0xF20, 0xF29},
      {0x1040, 0x1049}, {0x1090, 0x1099}, {0x17E0, 0x17E9}, {0x1810, 0x1819},
      {0xFF10, 0xFF19},
  };
  for (const auto& r : kNd) {
    if (c >= r[0] && c <= r[1]) return true;
  }
  return false;
}

// ---------------------------------------------------------------------------
// The qwen pre-tokenizer, by hand: std::regex in ECMAScript mode has neither
// \p{L}/\p{N} nor the (?!...) lookahead the pattern needs.
//
//   (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])
//   |[^\r\n\p{L}\p{N}]?\p{L}+
//   |\p{N}
//   | ?[^\s\p{L}\p{N}]+[\r\n]*
//   |\s*[\r\n]+
//   |\s+(?!\S)
//   |\s+
// ---------------------------------------------------------------------------

bool is_cr_lf(uint32_t c) { return c == '\r' || c == '\n'; }

// Length of the contraction starting at cps[i], or 0.
size_t contraction_len(const std::vector<Cp>& cps, size_t i) {
  if (i + 1 >= cps.size() || cps[i].c != '\'') return 0;
  auto eq = [&](size_t k, char a, char b) {
    return cps[i + k].c == static_cast<uint32_t>(a) || cps[i + k].c == static_cast<uint32_t>(b);
  };
  if (eq(1, 's', 'S') || eq(1, 't', 'T') || eq(1, 'm', 'M') || eq(1, 'd', 'D')) return 2;
  if (i + 2 < cps.size()) {
    if ((eq(1, 'r', 'R') && eq(2, 'e', 'E')) || (eq(1, 'v', 'V') && eq(2, 'e', 'E')) ||
        (eq(1, 'l', 'L') && eq(2, 'l', 'L'))) {
      return 3;
    }
  }
  return 0;
}

std::vector<std::string> pre_split(const std::string& text, bool llama_pre) {
  const std::vector<Cp> cps = decode_utf8(text);
  const size_t n = cps.size();
  std::vector<std::string> out;
  auto emit = [&](size_t a, size_t b) {
    out.push_back(text.substr(cps[a].off, cps[b - 1].off + cps[b - 1].len - cps[a].off));
  };
  size_t i = 0;
  while (i < n) {
    if (const size_t cl = contraction_len(cps, i)) {
      emit(i, i + cl);
      i += cl;
      continue;
    }
    // [^\r\n\p{L}\p{N}]?\p{L}+
    {
      size_t j = i;
      if (!is_letter_cp(cps[j].c) && !is_number_cp(cps[j].c) && !is_cr_lf(cps[j].c)) ++j;
      if (j < n && is_letter_cp(cps[j].c)) {
        while (j < n && is_letter_cp(cps[j].c)) ++j;
        emit(i, j);
        i = j;
        continue;
      }
    }
    // \p{N}{1,3} on llama-bpe/llama3, \p{N} on qwen/gpt-2 style.
    if (is_number_cp(cps[i].c)) {
      size_t j = i + 1;
      const size_t lim = llama_pre ? 3 : 1;
      while (j < n && j - i < lim && is_number_cp(cps[j].c)) ++j;
      emit(i, j);
      i = j;
      continue;
    }
    // ?[^\s\p{L}\p{N}]+[\r\n]*
    {
      size_t j = i;
      if (cps[j].c == ' ') ++j;
      size_t k = j;
      while (k < n && !is_space_cp(cps[k].c) && !is_letter_cp(cps[k].c) &&
             !is_number_cp(cps[k].c)) {
        ++k;
      }
      if (k > j) {
        while (k < n && is_cr_lf(cps[k].c)) ++k;
        emit(i, k);
        i = k;
        continue;
      }
    }
    // \s*[\r\n]+ -- greedy \s* then a newline run, so the match ends at the
    // last newline inside the whitespace run.
    {
      size_t j = i;
      while (j < n && is_space_cp(cps[j].c)) ++j;
      size_t last = n;
      for (size_t q = i; q < j; ++q) {
        if (is_cr_lf(cps[q].c)) last = q;
      }
      if (j > i && last != n) {
        emit(i, last + 1);
        i = last + 1;
        continue;
      }
    }
    // \s+(?!\S) -- the whole run at end of input, otherwise all but its last
    // codepoint so the lookahead still sees whitespace.
    {
      size_t j = i;
      while (j < n && is_space_cp(cps[j].c)) ++j;
      if (j > i) {
        const size_t e = (j == n) ? j : j - 1;
        if (e > i) {
          emit(i, e);
          i = e;
          continue;
        }
      }
    }
    // \s+
    {
      size_t j = i;
      while (j < n && is_space_cp(cps[j].c)) ++j;
      if (j > i) {
        emit(i, j);
        i = j;
        continue;
      }
    }
    emit(i, i + 1);
    ++i;
  }
  return out;
}

std::string byte_encode(const std::string& s) {
  init_byte_table();
  std::string out;
  out.reserve(s.size() * 2);
  for (unsigned char b : s) append_utf8(out, g_byte_to_cp[b]);
  return out;
}

std::vector<std::string> split_codepoints(const std::string& s) {
  std::vector<std::string> out;
  for (const Cp& c : decode_utf8(s)) out.push_back(s.substr(c.off, c.len));
  return out;
}

}  // namespace

Tokenizer Tokenizer::load(const std::vector<std::string>& shards) {
  init_byte_table();
  Tokenizer tk;
  std::vector<std::string> merges;

  for (const std::string& path : shards) {
    Hdr h(path);
    char magic[4];
    h.read_raw(magic, 4);
    if (std::memcmp(magic, "GGUF", 4) != 0) {
      throw std::runtime_error("not a GGUF file: " + path);
    }
    if (h.pod<uint32_t>() != 3) throw std::runtime_error("unsupported GGUF version in " + path);
    h.pod<uint64_t>();  // n_tensors
    const uint64_t n_kv = h.pod<uint64_t>();

    for (uint64_t i = 0; i < n_kv; ++i) {
      const std::string key = h.str();
      const uint32_t t = h.pod<uint32_t>();

      if (key == "tokenizer.ggml.tokens" && t == 9) {
        const uint32_t et = h.pod<uint32_t>();
        const uint64_t n = h.pod<uint64_t>();
        if (et != 8) throw std::runtime_error("tokenizer.ggml.tokens is not a string array");
        tk.tokens_.reserve(static_cast<size_t>(n));
        for (uint64_t k = 0; k < n; ++k) tk.tokens_.push_back(h.str());
      } else if (key == "tokenizer.ggml.merges" && t == 9) {
        const uint32_t et = h.pod<uint32_t>();
        const uint64_t n = h.pod<uint64_t>();
        if (et != 8) throw std::runtime_error("tokenizer.ggml.merges is not a string array");
        merges.reserve(static_cast<size_t>(n));
        for (uint64_t k = 0; k < n; ++k) merges.push_back(h.str());
      } else if (key == "tokenizer.ggml.token_type" && t == 9) {
        const uint32_t et = h.pod<uint32_t>();
        const uint64_t n = h.pod<uint64_t>();
        if (et == 5) {  // i32
          tk.types_.resize(static_cast<size_t>(n));
          h.read_raw(reinterpret_cast<char*>(tk.types_.data()), static_cast<size_t>(n * 4));
          if (!h.ok()) throw std::runtime_error("truncated token_type array: " + path);
        } else {
          h.skip(n * scalar_size(et));  // not i32: step over it, the caller keeps defaults
        }
      } else if (key == "tokenizer.ggml.model" && t == 8) {
        tk.model_ = h.str();
      } else if (key == "tokenizer.ggml.pre" && t == 8) {
        tk.pre_ = h.str();
        tk.llama_pre_ = (tk.pre_ == "llama3" || tk.pre_ == "llama-bpe");
      } else if (key == "tokenizer.ggml.bos_token_id") {
        tk.bos_id_ = static_cast<uint32_t>(read_scalar_u64(h, t));
      } else if (key == "tokenizer.ggml.eos_token_id") {
        tk.eos_id_ = static_cast<uint32_t>(read_scalar_u64(h, t));
      } else if (key == "tokenizer.ggml.padding_token_id") {
        tk.pad_id_ = static_cast<uint32_t>(read_scalar_u64(h, t));
      } else if (key == "tokenizer.ggml.add_bos_token") {
        tk.add_bos_ = read_scalar_u64(h, t) != 0;
      } else if (key == "tokenizer.ggml.add_eos_token") {
        tk.add_eos_ = read_scalar_u64(h, t) != 0;
      } else {
        skip_value(h, t);
      }
    }
    if (!tk.tokens_.empty()) break;  // the vocabulary lives in one shard
  }

  if (tk.tokens_.empty()) throw std::runtime_error("no tokenizer.ggml.tokens in the shards");
  if (tk.types_.size() != tk.tokens_.size()) tk.types_.assign(tk.tokens_.size(), 1);
  tk.gemma4_ = (tk.model_ == "gemma4");

  for (size_t i = 0; i < tk.tokens_.size(); ++i) {
    tk.ids_.emplace(tk.tokens_[i], static_cast<uint32_t>(i));
  }
  for (size_t i = 0; i < merges.size(); ++i) {
    const size_t sp = merges[i].find(' ');
    if (sp == std::string::npos) continue;
    tk.ranks_.emplace(std::make_pair(merges[i].substr(0, sp), merges[i].substr(sp + 1)),
                      static_cast<uint32_t>(i));
  }
  for (size_t i = 0; i < tk.tokens_.size(); ++i) {
    if ((tk.types_[i] == kTokenControl || tk.types_[i] == kTokenUserDefined) &&
        !tk.tokens_[i].empty()) {
      tk.specials_.emplace_back(tk.tokens_[i], static_cast<uint32_t>(i));
    }
  }
  std::sort(tk.specials_.begin(), tk.specials_.end(),
            [](const std::pair<std::string, uint32_t>& a,
               const std::pair<std::string, uint32_t>& b) {
              if (a.first.size() != b.first.size()) return a.first.size() > b.first.size();
              return a.second < b.second;
            });
  return tk;
}

std::vector<uint32_t> Tokenizer::encode_piece(const std::string& text) const {
  std::vector<uint32_t> out;
  if (gemma4_) return encode_gemma4(text);
  for (const std::string& piece : pre_split(text, llama_pre_)) {
    std::vector<std::string> syms = split_codepoints(byte_encode(piece));
    while (syms.size() > 1) {
      uint32_t best = UINT32_MAX;
      size_t at = syms.size();
      for (size_t i = 0; i + 1 < syms.size(); ++i) {
        auto it = ranks_.find({syms[i], syms[i + 1]});
        if (it != ranks_.end() && it->second < best) {
          best = it->second;
          at = i;
        }
      }
      if (at == syms.size()) break;
      syms[at] += syms[at + 1];
      syms.erase(syms.begin() + static_cast<std::ptrdiff_t>(at) + 1);
    }
    for (const std::string& s : syms) {
      auto it = ids_.find(s);
      if (it != ids_.end()) {
        out.push_back(it->second);
        continue;
      }
      // Not a vocabulary entry: fall back to the single-byte tokens, which is
      // what a byte-level vocabulary is guaranteed to cover.
      for (const Cp& c : decode_utf8(s)) {
        if (c.c < g_cp_to_byte.size() && g_cp_to_byte[c.c] >= 0) {
          const std::string hex = "<0x" +
                                  std::string(1, "0123456789ABCDEF"[g_cp_to_byte[c.c] >> 4]) +
                                  std::string(1, "0123456789ABCDEF"[g_cp_to_byte[c.c] & 0xF]) +
                                  ">";
          auto bit = ids_.find(hex);
          if (bit != ids_.end()) out.push_back(bit->second);
        }
      }
    }
  }
  return out;
}

void Tokenizer::bpe_chunk_gemma(const std::string& escaped, std::vector<uint32_t>& out) const {
  if (escaped.empty()) return;
  std::vector<std::string> syms = split_codepoints(escaped);
  while (syms.size() > 1) {
    uint32_t best = UINT32_MAX;
    size_t at = syms.size();
    for (size_t i = 0; i + 1 < syms.size(); ++i) {
      auto it = ranks_.find(std::make_pair(syms[i], syms[i + 1]));
      if (it != ranks_.end() && it->second < best) {
        best = it->second;
        at = i;
      }
    }
    if (at == syms.size()) break;
    syms[at] += syms[at + 1];
    syms.erase(syms.begin() + static_cast<std::ptrdiff_t>(at) + 1);
  }
  for (const std::string& s : syms) {
    auto it = ids_.find(s);
    if (it != ids_.end()) {
      out.push_back(it->second);
      continue;
    }
    for (size_t k = 0; k < s.size(); ++k) {
      const unsigned char b = static_cast<unsigned char>(s[k]);
      char hex[6] = {'<', '0', 'x', "0123456789ABCDEF"[b >> 4], "0123456789ABCDEF"[b & 15], '>'};
      auto bit = ids_.find(std::string(hex, 6));
      if (bit != ids_.end()) out.push_back(bit->second);
    }
  }
}

std::vector<uint32_t> Tokenizer::encode_gemma4(const std::string& text) const {
  static const char kMark[] = "\xe2\x96\x81";
  std::vector<uint32_t> out;
  size_t p = 0;
  const size_t len = text.size();
  while (p < len) {
    if (text[p] == '\n') {
      size_t e = p;
      while (e < len && text[e] == '\n') ++e;
      std::string run;
      for (size_t i = p; i < e; ++i) run += text[i];
      auto it = ids_.find(run);
      if (it != ids_.end()) {
        out.push_back(it->second);
      } else {
        bpe_chunk_gemma(run, out);
      }
      p = e;
    } else {
      size_t e = p;
      while (e < len && text[e] != '\n') ++e;
      std::string esc;
      for (size_t i = p; i < e; ++i) {
        if (text[i] == ' ') {
          esc += kMark[0];
          esc += kMark[1];
          esc += kMark[2];
        } else {
          esc += text[i];
        }
      }
      bpe_chunk_gemma(esc, out);
      p = e;
    }
  }
  return out;
}

std::vector<uint32_t> Tokenizer::encode(const std::string& text) const {
  init_byte_table();
  std::vector<uint32_t> out;
  if (add_bos_) out.push_back(bos_id_);
  std::string chunk;
  size_t i = 0;
  while (i < text.size()) {
    uint32_t sid = 0;
    size_t slen = 0;
    for (const auto& s : specials_) {
      if (s.first.size() <= text.size() - i &&
          text.compare(i, s.first.size(), s.first) == 0) {
        sid = s.second;
        slen = s.first.size();
        break;
      }
    }
    if (slen) {
      if (!chunk.empty()) {
        const std::vector<uint32_t> p = encode_piece(chunk);
        out.insert(out.end(), p.begin(), p.end());
        chunk.clear();
      }
      out.push_back(sid);
      i += slen;
    } else {
      chunk += text[i];
      ++i;
    }
  }
  if (!chunk.empty()) {
    const std::vector<uint32_t> p = encode_piece(chunk);
    out.insert(out.end(), p.begin(), p.end());
  }
  if (add_eos_) out.push_back(eos_id_);
  return out;
}

std::string Tokenizer::decode(const std::vector<uint32_t>& ids) const {
  init_byte_table();
  std::string out;
  for (uint32_t id : ids) {
    if (id >= tokens_.size()) continue;
    const std::string& tk = tokens_[id];
    if (is_literal(id)) {
      out += tk;  // specials are stored as their literal UTF-8 spelling
      continue;
    }
    if (is_byte(id) && tk.size() == 6 && tk[0] == '<' && tk[1] == '0' && tk[2] == 'x') {
      const auto hex = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
      };
      const int hi = hex(tk[3]), lo = hex(tk[4]);
      if (hi >= 0 && lo >= 0) out += static_cast<char>(hi * 16 + lo);
      continue;
    }
    if (gemma4_) {
      // Raw UTF-8 vocabulary with U+2581 standing for a space.
      for (size_t i = 0; i < tk.size();) {
        if (i + 2 < tk.size() && static_cast<unsigned char>(tk[i]) == 0xE2 &&
            static_cast<unsigned char>(tk[i + 1]) == 0x96 &&
            static_cast<unsigned char>(tk[i + 2]) == 0x81) {
          out += ' ';
          i += 3;
        } else {
          out += tk[i++];
        }
      }
      continue;
    }
    for (const Cp& c : decode_utf8(tk)) {
      if (c.c < g_cp_to_byte.size() && g_cp_to_byte[c.c] >= 0) {
        out += static_cast<char>(g_cp_to_byte[c.c]);
      } else {
        out += tk.substr(c.off, c.len);
      }
    }
  }
  return out;
}

}  // namespace kllm

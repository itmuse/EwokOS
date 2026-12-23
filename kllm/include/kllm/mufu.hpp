// Host replicas of the NVIDIA MUFU special-function unit, bit for bit.
//
// The Metal kernel (src/backend/metal/kernels.metal) already carries a bit-exact
// model of the sm_121 SFU, recovered from the SFU-Sim model and validated
// against CUDA ex2/lg2/rcp/rsqrt .approx.ftz over ~55M inputs. The host router
// needs the same two instructions - ex2.approx.ftz (what expf lowers to under
// -use_fast_math) and rcp.approx.ftz (what 1/x and a/b lower to) - so the model
// lives here in C++ and the .metal file keeps its own copy for the shader.
//
// Tables and the truncated-square correction are the ones kernels.metal uses;
// only the syntax changed.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

namespace kllm {
namespace mufu {

inline constexpr int32_t kEx2A[64] = {494,501,506,511,518,521,527,532,541,546,551,559,564,568,577,583,589,596,600,609,615,622,627,633,641,647,655,661,670,677,686,691,699,705,715,721,730,739,748,753,763,773,779,787,796,806,813,822,833,842,849,858,870,877,887,896,909,917,925,938,946,959,969,980};

inline constexpr int32_t kEx2B[64] = {22713,22960,23210,23463,23718,23977,24238,24502,24768,25038,25311,25586,25865,26147,26431,26719,27010,27304,27602,27902,28206,28513,28824,29138,29455,29776,30100,30428,30759,31094,31432,31775,32121,32471,32824,33182,33543,33908,34277,34651,35028,35409,35795,36185,36579,36977,37380,37787,38198,38614,39035,39460,39889,40324,40763,41207,41655,42109,42568,43031,43500,43973,44452,44936};

inline constexpr int64_t kEx2C[64] = {274877937634,277871155170,280896985058,283955738594,287047833570,290173564898,293333342178,296527542242,299756525538,303020652514,306320316386,309655943138,313027868642,316436518882,319882295266,323365582818,326886799330,330446362594,334044674018,337682192354,341359302626,345076471778,348834093026,352632649698,356472567778,360354297826,364278298594,368245037026,372254955490,376308545506,380406290402,384548632546,388736088034,392969156578,397248313314,401574049762,405946906594,410367383522,414835996642,419353253858,423919712226,428535896034,433202354146,437919610850,442688239586,447508797410,452381849570,457307961314,462287730658,467321706466,472410503138,477554726882,482754959330,488011814882,493325907938,498697877474,504128346082,509617936354,515167311842,520777111522,526448007138,532180654050,537975715810,543833888738};

inline constexpr int32_t kRcpA[128] = {-65534,-64522,-63533,-62567,-61622,-60699,-59797,-58914,-58051,-57207,-56381,-55572,-54781,-54007,-53249,-52507,-51780,-51068,-50371,-49688,-49019,-48363,-47721,-47091,-46473,-45868,-45274,-44692,-44121,-43560,-43011,-42471,-41942,-41423,-40913,-40412,-39921,-39439,-38965,-38500,-38043,-37594,-37153,-36720,-36294,-35876,-35464,-35060,-34663,-34272,-33888,-33511,-33140,-32774,-32415,-32062,-31714,-31373,-31036,-30705,-30379,-30059,-29743,-29432,-29127,-28826,-28529,-28237,-27950,-27667,-27388,-27114,-26843,-26577,-26314,-26056,-25801,-25550,-25302,-25058,-24818,-24581,-24348,-24117,-23890,-23667,-23446,-23228,-23014,-22802,-22593,-22388,-22184,-21984,-21787,-21592,-21399,-21209,-21022,-20837,-20655,-20475,-20297,-20122,-19949,-19778,-19609,-19443,-19278,-19116,-18956,-18797,-18641,-18487,-18334,-18184,-18035,-17888,-17743,-17600,-17458,-17318,-17180,-17043,-16908,-16775,-16643,-16513};

inline constexpr int32_t kRcpB[128] = {1013,989,966,945,923,902,883,863,845,827,809,791,774,758,742,727,711,696,682,669,656,642,631,618,605,594,582,572,561,549,540,529,519,510,501,490,482,474,465,457,449,441,433,426,418,412,403,397,390,383,377,371,366,358,353,348,341,337,331,326,320,316,310,305,302,297,291,287,283,279,274,271,266,263,258,256,251,248,243,240,237,233,231,226,223,222,218,214,212,208,205,204,199,197,196,193,189,186,184,182,180,178,175,173,171,169,166,165,161,160,159,155,154,153,150,149,147,145,143,143,140,138,137,135,133,132,131,130};

inline constexpr int64_t kRcpC[128] = {549755815911,545494157287,541298051047,537165998055,533096548327,529088317415,525139904486,521249966055,517417240551,513640482791,509918455783,506249963495,502633900007,499069126631,495554553831,492089133031,488671848423,485301700580,481977714663,478698948582,475464493031,472273463271,469124966375,466018191335,462952277991,459926456292,456939915238,453991909348,451081717734,448208578534,445371820007,442570729447,439804667879,437072963559,434374969319,431710103526,429077719015,426477258727,423908116455,421369751527,418861590503,416383117287,413933807591,411513145318,409120622566,406755764196,404418086887,402107123687,399822432231,397563537383,395330029543,393121499111,390937487334,388777609190,386641463271,384528664550,382438844391,380371617767,378326599654,376303454183,374301845479,372321421286,370361837543,368422758374,366503888871,364604917735,362725509095,360865368039,359024224231,357201758183,355397715942,353611802599,351843739623,350093273062,348360132582,346644072416,344944846823,343262185446,341595867111,339945637862,338311284711,336692578279,335089280999,333501179879,331928053735,330369705959,328825923558,327296501734,325781243878,324279953382,322792417255,321318488036,319857944551,318410622951,316976343014,315554924518,314146195431,312749991911,311366150118,309994481639,308634863591,307287107559,305951074279,304626616295,303313569767,302011787238,300721145831,299441481703,298172663783,296914552804,295667009511,294429911015,293203118055,291986507751,290779949030,289583335399,288396511207,287219378151,286051829733,284893710311,283744954342,282605422566,281475000295,280353581031,279241066471,278137350119,277042309095,275955869671};


inline uint32_t to_bits(float x) {
  uint32_t u;
  std::memcpy(&u, &x, sizeof u);
  return u;
}

inline float from_bits(uint32_t u) {
  float x;
  std::memcpy(&x, &u, sizeof x);
  return x;
}

inline int bsr64(uint64_t v) { return v ? 63 - __builtin_clzll(v) : 0; }

// The truncated square the SFU uses for the quadratic term: v*v minus the
// product bits that fall below the 14 kept, shifted down to 15 bits.
inline uint32_t trunc_square(uint32_t v, uint32_t shift) {
  const uint32_t sq = v * v;
  uint32_t low = 0u;
  for (int m = 0; m < 14; ++m) {
    if (((v >> m) & 1u) != 0u) low += (v << m) & 0x3FFFu;
  }
  return (sq - low) >> shift;
}

// MUFU.EX2.APPROX.FTZ
inline uint32_t ex2_bits(uint32_t bits) {
  const int e = static_cast<int>((bits >> 23) & 0xFFu);
  const int E = e - 127;
  const uint32_t sgn = bits >> 31;
  if (e == 0xFF) {
    return (bits & 0x7FFFFFu) ? 0x7FFFFFFFu : ((~(0u - sgn)) & 0x7F800000u);
  }
  if (E > 6) return ((~(0u - sgn)) & 0x7F800000u);

  int64_t n = 0;
  int seg = 0;
  uint32_t ell = 0;
  if (e == 0 || E < -23) {
    seg = 0;
    ell = 0;
    n = 0;
  } else {
    const uint32_t m24 = (bits & 0x7FFFFFu) | 0x800000u;
    if (E < 0) {
      const uint32_t ff = m24 >> static_cast<uint32_t>(-E);
      if (sgn != 0u) {
        n = -1;
        const uint32_t cx = 0x7FFFFFu - ff;
        seg = static_cast<int>(cx >> 17);
        ell = cx & 0x1FFFFu;
      } else {
        n = 0;
        seg = static_cast<int>(ff >> 17);
        ell = ff & 0x1FFFFu;
      }
    } else {
      const uint64_t fx = static_cast<uint64_t>(m24) << static_cast<uint32_t>(E);
      if (sgn != 0u) {
        const uint32_t nm = static_cast<uint32_t>(fx >> 23);
        const uint32_t fr = static_cast<uint32_t>(fx & 0x7FFFFFu);
        n = -static_cast<int64_t>(nm) - static_cast<int64_t>(fr != 0u);
        if (n == -128) return 0u;
        if (fr == 0u) {
          seg = 0;
          ell = 0;
        } else {
          const uint32_t cx = 0x7FFFFFu - fr;
          seg = static_cast<int>(cx >> 17);
          ell = cx & 0x1FFFFu;
        }
      } else {
        n = static_cast<int64_t>(fx >> 23);
        seg = static_cast<int>((fx >> 17) & 0x3Fu);
        ell = static_cast<uint32_t>(fx & 0x1FFFFu);
      }
    }
  }

  const uint32_t t15 = trunc_square(ell >> 2, 15);
  const int64_t y = (kEx2C[seg] + static_cast<int64_t>(kEx2B[seg]) * static_cast<int64_t>(ell) +
                     static_cast<int64_t>(kEx2A[seg]) * static_cast<int64_t>(t15)) >>
                    15;
  uint32_t r = (0x3F000000u | static_cast<uint32_t>(y)) +
               static_cast<uint32_t>(static_cast<uint64_t>(n) << 23);
  if ((r & 0x7F800000u) == 0u) r = 0u;  // .ftz
  return r;
}

// MUFU.RCP.APPROX.FTZ
inline uint32_t rcp_bits(uint32_t bits) {
  const uint32_t sign = bits & 0x80000000u;
  const uint32_t mag = bits & 0x7FFFFFFFu;
  if (mag > 0x7F800000u) return 0x7FFFFFFFu;
  if (mag == 0x7F800000u) return sign;
  if ((bits & 0x7F800000u) == 0u) return sign | 0x7F800000u;

  uint32_t frac = bits & 0x7FFFFFu;
  const int e = static_cast<int>((bits >> 23) & 0xFFu);
  int r8;
  int rax32;
  if (e != 0) {
    r8 = -24 - (e - 127);
    rax32 = e - 127;
  } else if (frac == 0u) {
    r8 = 126;
    rax32 = -150;
  } else {
    const int t = 31 - __builtin_clz(frac);
    r8 = 125 - t;
    rax32 = t - 149;
    frac = (frac << static_cast<uint32_t>(t - 8)) & 0x7FFFFFu;
  }

  const int seg = static_cast<int>(frac >> 16);
  const uint32_t ell = frac & 0xFFFFu;
  const uint32_t t15 = trunc_square(ell >> 1, 15);
  const int64_t y = (kRcpC[seg] + static_cast<int64_t>(kRcpA[seg]) * static_cast<int64_t>(ell) +
                     static_cast<int64_t>(kRcpB[seg]) * static_cast<int64_t>(t15)) >>
                    15;
  if (static_cast<int>(y) == 0) return sign;

  const int t = bsr64(static_cast<uint64_t>(y));
  r8 = r8 + t;
  if (r8 > 127) return sign | 0x7F800000u;

  uint64_t sig;
  if (r8 < -126) {
    const int cx = rax32 - 125;
    if (cx <= 0) {
      sig = static_cast<uint64_t>(y) << static_cast<uint32_t>(125 - rax32);
    } else {
      sig = static_cast<uint64_t>(y) >> static_cast<uint32_t>(cx);
      const uint64_t rem = static_cast<uint64_t>(y) & ((static_cast<uint64_t>(1) << static_cast<uint32_t>(cx)) - 1);
      const uint64_t hf = static_cast<uint64_t>(1) << static_cast<uint32_t>(cx - 1);
      if (hf < rem) {
        sig++;
      } else if (hf == rem) {
        sig = (sig + 1ULL) & ~1ULL;
      }
    }
    if (sig <= 0x7FFFFFull) return sign;
    return sign | 0x800000u;
  }

  const int sh = t - 23;
  if (sh > 0) {
    sig = static_cast<uint64_t>(y) >> static_cast<uint32_t>(sh);
    const uint64_t rem = static_cast<uint64_t>(y) & ((static_cast<uint64_t>(1) << static_cast<uint32_t>(sh)) - 1);
    const uint64_t hf = static_cast<uint64_t>(1) << static_cast<uint32_t>(sh - 1);
    if (hf < rem) {
      sig++;
    } else if (hf == rem) {
      sig = (sig + 1ULL) & ~1ULL;
    }
  } else {
    sig = static_cast<uint64_t>(y) << static_cast<uint32_t>(-sh);
  }
  if (sig == 0x1000000ull) {
    r8++;
    if (r8 == 128) return sign | 0x7F800000u;
    sig = 0;
  }
  return sign | ((static_cast<uint32_t>(r8 + 127) << 23) | (static_cast<uint32_t>(sig) & 0x7FFFFFu));
}

// .ftz arithmetic: denormal inputs and outputs flush to zero, NaN canonicalises
// to the quiet 0x7FFFFFFF the hardware produces.
inline float ftz(float x) {
  const uint32_t b = to_bits(x);
  if ((b & 0x7F800000u) == 0u) return from_bits(b & 0x80000000u);
  return x;
}

inline float canon_nan(float r) {
  const uint32_t b = to_bits(r);
  if ((b & 0x7F800000u) == 0x7F800000u && (b & 0x7FFFFFu) != 0u) return from_bits(0x7FFFFFFFu);
  return r;
}

inline float fmul(float a, float b) { return canon_nan(ftz(ftz(a) * ftz(b))); }
inline float fadd(float a, float b) { return canon_nan(ftz(ftz(a) + ftz(b))); }
inline float fsub(float a, float b) { return canon_nan(ftz(ftz(a) - ftz(b))); }

// fma.rn.ftz.f32: one rounding for the whole fused expression, which is what
// nvcc's default -fmad=true turns every `acc += v*u` in a ggml kernel into.
inline float fma_f(float a, float b, float c) {
  return canon_nan(ftz(std::fmaf(ftz(a), ftz(b), ftz(c))));
}

// max.ftz.f32: a NaN operand loses, and +0.0 beats -0.0.
inline float fmax(float a, float b) {
  const float aa = ftz(a);
  const float bb = ftz(b);
  if (aa != aa) return bb;
  if (bb != bb) return aa;
  if (aa == 0.0f && bb == 0.0f) return from_bits(0u);
  return aa > bb ? aa : bb;
}

// fminf(fmaxf(x, lo), hi) as clamp.cu writes it.
inline float clamp_f(float x, float lo, float hi) {
  const float t = (x != x) ? lo : (x < lo ? lo : x);
  return (t != t) ? hi : (t > hi ? hi : t);
}

constexpr uint32_t kLog2eBits = 0x3FB8AA3Bu;

// expf(x) under -use_fast_math: mul.ftz by log2(e), then MUFU.EX2.
inline float exp_f(float x) {
  return from_bits(ex2_bits(to_bits(fmul(x, from_bits(kLog2eBits)))));
}

// rcp.approx.ftz
inline float rcp_f(float x) { return from_bits(rcp_bits(to_bits(x))); }

// div.approx.ftz: the hardware reciprocal followed by a multiply.
inline float div_f(float a, float b) { return fmul(a, rcp_f(b)); }

}  // namespace mufu
}  // namespace kllm

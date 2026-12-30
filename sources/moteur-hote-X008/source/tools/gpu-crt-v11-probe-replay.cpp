#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "../src/MinimumMeritFilter.h"
#include "../src/gpu/plugin/v2/GpuExecutorLoader.h"
#include "../src/gpu/plugin/v2/GpuJobBuilder.h"

// These two headers are supplied by the pinned Frontier V11 include directory.
// The invocation launcher verifies their SHA-256 identities before executing
// this isolated probe, and each receipt records the expected identities.
#include "m19_multi_net_scheduler.h"
#include "pari_exact_runtime.h"

#include <windows.h>
#include <bcrypt.h>

#include <gmp.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#pragma comment(lib, "bcrypt.lib")

namespace {

using gapminer::gpu::GpuMiningMode;
using gapminer::gpu::GpuWork;
using gapminer::gpu::LittleEndianWords;
using gapminer::gpu::plugin::v2::GpuCrtJobRequest;
using gapminer::gpu::plugin::v2::GpuExecutorLoader;
using gapminer::gpu::plugin::v2::build_gpu_crt_job;
using gapminer::minimum_merit::EndpointProof;
using gapminer::minimum_merit::IntervalDecision;
using gapminer::minimum_merit::RequestedMeritQ48;
using gapminer::minimum_merit::classify_verified_bracket;
using gapminer::minimum_merit::make_below_target_certificate;

constexpr std::uint64_t kM19Q48 = UINT64_C(19) << 48u;
constexpr std::uint32_t kGoldenRows = 32768u;
constexpr std::uint32_t kPartitionStride = 4096u;
constexpr std::uint32_t kProbeCapacity = 4096u;
constexpr std::uint32_t kCanonicalScanBegin = 1u;
constexpr std::uint32_t kCanonicalScanEnd = 11319u;
constexpr std::uint64_t kCanonicalWinningRow = UINT64_C(2440);
constexpr std::uint32_t kCanonicalRows = 2u;
constexpr std::uint32_t kCanonicalSecondRowFirstPositive = 183u;
constexpr std::uint32_t kCanonicalNonce = 380u;
constexpr std::uint64_t kCanonicalTarget = UINT64_C(5881689389564030);
constexpr std::uint32_t kCanonicalShift = 512u;

const char kGoldenFieldSha256[] =
    "4a6e2074ecfb028579b820f6af061200e6452da56079fe9975489f7afdc688eb";
const char kGoldenCompositeSha256[] =
    "4a3bed6235c3afdc564400ad85c95a5a71bed1ad7666b58e1adcc325174cb10e";
const char kGoldenCorpusDescriptorSha256[] =
    "e4772098e74d029c4d8eae108b3347b270ceac9f197efee59784b008b12a38b7";
const char kPariDllSha256[] =
    "0a225b56851fe2db6ffec4e4553c666548960409c21318dd8f45069c8bebf606";
const char kGoldenExpectedLeft[] =
    "1942668921904212446341936935440860827000792970631649191124337961284102327559737005911";
const char kGoldenExpectedRight[] =
    "1942668921904212446341936935440860827000792970631649191124337961284102327559737009913";
constexpr std::uint32_t kGoldenExpectedLeftIndex = 16384u;
constexpr std::uint32_t kGoldenExpectedRightIndex = 18385u;

const char kPrimorial[] =
    "4537256214929832278320159810864229603125529382310666386381981807541745792186181037160896178046321340395764004807452678699031415026934730229082521540090";
const char kCrtOffset[] =
    "1875887105388069727102807378323960833605233627723301608833057066344822268455813619811410296880504231616067621752626649177623607359432552257732935422260";
const std::uint32_t kHashWords[8] = {
    UINT32_C(0x892264df), UINT32_C(0xe4c2c259),
    UINT32_C(0x453ca22d), UINT32_C(0xb3b81997),
    UINT32_C(0xd0e19bc6), UINT32_C(0x8032638f),
    UINT32_C(0xb61c1d47), UINT32_C(0xe2f1bc39)};

const char kM19AdaptiveHeaderSha256[] =
    "b3b24a48b8e6bfbd119e860835b97fbe9097963e98245d9cc9838feafee30f51";
const char kM19MultiHeaderSha256[] =
    "77cea3ffab2090210be18ba8d93a8a695f1ca04332ef06d9f50ea8a07084b071";
const char kMinimumMeritHeaderSha256[] =
    "e4cdc53f966c800d3404edc760b7c35f5d56fdace9c469eceefb4bdcb090ecae";
const char kCanonicalReplaySourceSha256[] =
    "2324e87b7d9b4f786cf72ea3ac9ce2d0e730480ade9ab1d322185d8c821d4bec";

[[noreturn]] void fail(const std::string &message) {
  throw std::runtime_error(message);
}

void require(bool condition, const std::string &message) {
  if (!condition) fail(message);
}

std::string lower_ascii(std::string value) {
  std::transform(value.begin(), value.end(), value.begin(),
                 [](unsigned char c) {
                   if (c >= 'A' && c <= 'Z') return static_cast<char>(c + 32);
                   return static_cast<char>(c);
                 });
  return value;
}

std::string hex_bytes(const std::uint8_t *bytes, std::size_t count) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string result(count * 2u, '0');
  for (std::size_t i = 0; i < count; ++i) {
    result[2u * i] = kHex[bytes[i] >> 4u];
    result[2u * i + 1u] = kHex[bytes[i] & 15u];
  }
  return result;
}

std::vector<std::uint8_t> read_binary(const std::filesystem::path &path) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  if (!input) fail("cannot open input: " + path.string());
  const std::streamoff size = input.tellg();
  if (size < 0) fail("cannot stat input: " + path.string());
  input.seekg(0);
  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(size));
  if (!bytes.empty())
    input.read(reinterpret_cast<char *>(bytes.data()), size);
  if (!input) fail("cannot read input: " + path.string());
  return bytes;
}

std::string sha256_bytes(const std::uint8_t *bytes, std::size_t count) {
  BCRYPT_ALG_HANDLE algorithm = nullptr;
  BCRYPT_HASH_HANDLE hash = nullptr;
  DWORD object_bytes = 0u;
  DWORD digest_bytes = 0u;
  DWORD transferred = 0u;
  auto close = [&]() {
    if (hash != nullptr) BCryptDestroyHash(hash);
    if (algorithm != nullptr) BCryptCloseAlgorithmProvider(algorithm, 0u);
  };
  if (BCryptOpenAlgorithmProvider(&algorithm, BCRYPT_SHA256_ALGORITHM,
                                  nullptr, 0u) < 0 ||
      BCryptGetProperty(algorithm, BCRYPT_OBJECT_LENGTH,
                        reinterpret_cast<PUCHAR>(&object_bytes),
                        sizeof(object_bytes), &transferred, 0u) < 0 ||
      BCryptGetProperty(algorithm, BCRYPT_HASH_LENGTH,
                        reinterpret_cast<PUCHAR>(&digest_bytes),
                        sizeof(digest_bytes), &transferred, 0u) < 0 ||
      digest_bytes != 32u) {
    close();
    fail("cannot initialize SHA-256 provider");
  }
  std::vector<std::uint8_t> object(object_bytes);
  std::vector<std::uint8_t> digest(digest_bytes);
  if (BCryptCreateHash(algorithm, &hash, object.data(), object_bytes,
                       nullptr, 0u, 0u) < 0) {
    close();
    fail("cannot create SHA-256 hash");
  }
  std::size_t cursor = 0u;
  while (cursor < count) {
    const ULONG chunk = static_cast<ULONG>(std::min<std::size_t>(
        count - cursor, (std::numeric_limits<ULONG>::max)()));
    if (BCryptHashData(hash, const_cast<PUCHAR>(bytes + cursor),
                       chunk, 0u) < 0) {
      close();
      fail("cannot update SHA-256 hash");
    }
    cursor += chunk;
  }
  if (BCryptFinishHash(hash, digest.data(), digest_bytes, 0u) < 0) {
    close();
    fail("cannot finish SHA-256 hash");
  }
  close();
  return hex_bytes(digest.data(), digest.size());
}

std::string sha256_file(const std::filesystem::path &path) {
  const std::vector<std::uint8_t> bytes = read_binary(path);
  return sha256_bytes(bytes.data(), bytes.size());
}

std::string json_escape(const std::string &text) {
  std::ostringstream output;
  for (unsigned char c : text) {
    switch (c) {
      case '\\': output << "\\\\"; break;
      case '"': output << "\\\""; break;
      case '\n': output << "\\n"; break;
      case '\r': output << "\\r"; break;
      case '\t': output << "\\t"; break;
      default:
        if (c < 0x20u) {
          output << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                 << static_cast<unsigned>(c) << std::dec;
        } else {
          output << static_cast<char>(c);
        }
    }
  }
  return output.str();
}

class Receipt {
 public:
  explicit Receipt(const std::filesystem::path &path) {
    if (path.empty()) return;
    if (std::filesystem::exists(path))
      fail("receipt path already exists (create-only): " + path.string());
    output_.open(path, std::ios::binary | std::ios::out);
    if (!output_) fail("cannot create receipt: " + path.string());
  }

  void line(const std::string &value) {
    if (output_) output_ << value << '\n';
  }

 private:
  std::ofstream output_;
};

struct Mpz {
  Mpz() { mpz_init(value); }
  explicit Mpz(unsigned long input) { mpz_init_set_ui(value, input); }
  Mpz(const Mpz &) = delete;
  Mpz &operator=(const Mpz &) = delete;
  ~Mpz() { mpz_clear(value); }
  mpz_t value;
};

void set_text(mpz_t value, const std::string &text, int base = 0) {
  if (mpz_set_str(value, text.c_str(), base) != 0)
    fail("invalid integer: " + text);
}

std::string mpz_text(mpz_srcptr value, int base = 10) {
  char *raw = mpz_get_str(nullptr, base, value);
  if (raw == nullptr) fail("GMP integer serialization failed");
  std::string result(raw);
  void (*free_function)(void *, std::size_t) = nullptr;
  mp_get_memory_functions(nullptr, nullptr, &free_function);
  free_function(raw, result.size() + 1u);
  return result;
}

std::string mpz_hex(mpz_srcptr value) {
  if (mpz_sgn(value) < 0) return "-0x" + mpz_text(value, 16).substr(1u);
  return "0x" + mpz_text(value, 16);
}

void import_words(mpz_t value, const gm_gpu_words_v2 &words) {
  require(words.word_count <= GM_GPU_V2_MAX_CANDIDATE_WORDS,
          "ABI word vector exceeds capacity");
  mpz_import(value, words.word_count, -1, sizeof(std::uint32_t), 0, 0,
             words.words_le);
}

bool canonical_nonzero_words(const gm_gpu_words_v2 &words,
                             std::uint32_t maximum_words) {
  if (words.struct_size != sizeof(words) ||
      words.abi_version != GM_GPU_ABI_V2 || words.reserved0 != 0u ||
      words.word_count == 0u || words.word_count > maximum_words ||
      words.words_le[words.word_count - 1u] == 0u)
    return false;
  for (std::uint32_t i = words.word_count;
       i < GM_GPU_V2_MAX_CANDIDATE_WORDS; ++i) {
    if (words.words_le[i] != 0u) return false;
  }
  return true;
}

LittleEndianWords export_words(mpz_srcptr value) {
  LittleEndianWords words((mpz_sizeinbase(value, 2) + 31u) / 32u, 0u);
  std::size_t written = 0u;
  mpz_export(words.data(), &written, -1, sizeof(std::uint32_t), 0, 0, value);
  if (written == 0u) written = 1u;
  words.resize(written);
  return words;
}

template <typename T>
void init_abi(T *value) {
  std::memset(value, 0, sizeof(*value));
  value->struct_size = sizeof(*value);
  value->abi_version = GM_GPU_ABI_V2;
}

std::wstring widen(const std::string &text) {
  return std::wstring(text.begin(), text.end());
}

void gapcoin_log2_fixed(mpz_t output, mpz_srcptr source,
                        std::uint32_t accuracy = 64u) {
  if (mpz_sgn(source) <= 0)
    fail("Gapcoin fixed logarithm needs a positive input");
  Mpz temporary;
  Mpz value;
  mpz_set(value.value, source);
  const std::uint64_t integer_log = mpz_sizeinbase(value.value, 2) - 1u;
  require(integer_log <=
              static_cast<std::uint64_t>(
                  (std::numeric_limits<mp_bitcnt_t>::max)()) - accuracy,
          "Gapcoin logarithm shift overflow");
  mpz_set_ui(output, static_cast<unsigned long>(integer_log));
  const mp_bitcnt_t shift =
      static_cast<mp_bitcnt_t>(integer_log + accuracy);
  mpz_mul_2exp(output, output, accuracy);
  mpz_mul_2exp(value.value, value.value, accuracy);
  std::uint32_t bits = 0u;
  for (;;) {
    mpz_fdiv_q_2exp(temporary.value, value.value, shift);
    while (mpz_cmp_ui(temporary.value, 2u) < 0 && bits <= accuracy) {
      mpz_mul(value.value, value.value, value.value);
      mpz_fdiv_q_2exp(value.value, value.value, shift);
      mpz_fdiv_q_2exp(temporary.value, value.value, shift);
      ++bits;
    }
    if (bits > accuracy) break;
    mpz_set_ui(temporary.value, 1u);
    mpz_mul_2exp(temporary.value, temporary.value, accuracy - bits);
    mpz_add(output, output, temporary.value);
    mpz_fdiv_q_2exp(value.value, value.value, 1u);
  }
}

std::uint64_t export_u64(mpz_srcptr value, const char *name) {
  if (mpz_sgn(value) < 0 || mpz_sizeinbase(value, 2) > 64u)
    fail(std::string(name) + " does not fit uint64");
  std::uint64_t result = 0u;
  std::size_t written = 0u;
  mpz_export(&result, &written, -1, sizeof(result), 0, 0, value);
  return result;
}

std::uint64_t exact_target_size(mpz_srcptr left,
                                std::uint64_t target_q48) {
  Mpz logarithm;
  Mpz target;
  Mpz result;
  Mpz log2e112;
  gapcoin_log2_fixed(logarithm.value, left);
  mpz_import(target.value, 1u, -1, sizeof(target_q48), 0, 0, &target_q48);
  if (mpz_set_str(log2e112.value,
                  "171547652b82fe1777d0ffda0d23a", 16) != 0)
    fail("cannot initialize Gapcoin log2(e) constant");
  mpz_mul(result.value, logarithm.value, target.value);
  mpz_fdiv_q(result.value, result.value, log2e112.value);
  return export_u64(result.value, "Gapcoin target size");
}

std::uint64_t exact_merit_q48(mpz_srcptr left, mpz_srcptr right) {
  require(mpz_cmp(right, left) > 0, "merit endpoints are reversed");
  Mpz logarithm;
  Mpz numerator;
  Mpz log2e112;
  gapcoin_log2_fixed(logarithm.value, left);
  if (mpz_set_str(log2e112.value,
                  "171547652b82fe1777d0ffda0d23a", 16) != 0)
    fail("cannot initialize Gapcoin log2(e) constant");
  mpz_sub(numerator.value, right, left);
  mpz_mul(numerator.value, numerator.value, log2e112.value);
  mpz_fdiv_q(numerator.value, numerator.value, logarithm.value);
  return export_u64(numerator.value, "Gapcoin merit");
}

std::uint32_t production_safe_close_threshold(mpz_srcptr exact_prime) {
  const std::uint64_t target_size = exact_target_size(exact_prime, kM19Q48);
  const auto certificate = make_below_target_certificate(
      RequestedMeritQ48(kM19Q48), target_size);
  require(certificate.greatest_rejectable_even_span <=
              std::numeric_limits<std::uint32_t>::max() - 2u,
          "minimum-merit certificate exceeds M19 scheduler coordinates");
  const std::uint32_t threshold = static_cast<std::uint32_t>(
      certificate.greatest_rejectable_even_span + 2u);
  require((threshold & 1u) == 0u && threshold >= 2u,
          "minimum-merit close threshold is not positive/even");
  if (certificate.greatest_rejectable_even_span >= 2u) {
    const std::uint64_t last_rejected_index =
        certificate.greatest_rejectable_even_span / 2u;
    require(classify_verified_bracket(
                0u, EndpointProof::exact_prime,
                last_rejected_index, EndpointProof::exact_prime,
                certificate) == IntervalDecision::reject_below_target,
            "MinimumMeritFilter rejected-boundary cross-check failed");
  }
  require(classify_verified_bracket(
              0u, EndpointProof::exact_prime,
              threshold / 2u, EndpointProof::exact_prime,
              certificate) == IntervalDecision::unknown_must_examine,
          "MinimumMeritFilter fail-open boundary cross-check failed");
  return threshold;
}

bool fermat_base2(mpz_srcptr candidate) {
  if (mpz_cmp_ui(candidate, 2u) < 0) return false;
  if (mpz_cmp_ui(candidate, 2u) == 0) return true;
  if (mpz_even_p(candidate) != 0) return false;
  Mpz exponent;
  Mpz residue;
  Mpz two(2u);
  mpz_sub_ui(exponent.value, candidate, 1u);
  mpz_powm(residue.value, two.value, exponent.value, candidate);
  return mpz_cmp_ui(residue.value, 1u) == 0;
}

bool euler_jacobi_base2(mpz_srcptr candidate) {
  if (mpz_cmp_ui(candidate, 3u) < 0 || mpz_even_p(candidate) != 0)
    return false;
  Mpz exponent;
  Mpz residue;
  Mpz expected;
  Mpz two(2u);
  mpz_sub_ui(exponent.value, candidate, 1u);
  mpz_fdiv_q_2exp(exponent.value, exponent.value, 1u);
  mpz_powm(residue.value, two.value, exponent.value, candidate);
  const unsigned long modulo_eight = mpz_fdiv_ui(candidate, 8u);
  if (modulo_eight == 1u || modulo_eight == 7u)
    return mpz_cmp_ui(residue.value, 1u) == 0;
  mpz_sub_ui(expected.value, candidate, 1u);
  return mpz_cmp(residue.value, expected.value) == 0;
}

#pragma pack(push, 1)
struct P4FieldHeader {
  char magic[8];
  std::uint32_t version;
  std::uint32_t bits;
  std::uint32_t rows;
  std::uint32_t sieve_bound;
  std::uint32_t segment_rows;
  std::uint32_t n0[16];
  std::uint8_t corpus[32];
};
#pragma pack(pop)
static_assert(sizeof(P4FieldHeader) == 124u, "P4FIELD layout changed");

struct GoldenField {
  P4FieldHeader header{};
  std::vector<std::uint32_t> n0;
  std::vector<std::uint32_t> survivors;
};

std::uint32_t mod_n0(const std::vector<std::uint32_t> &n0,
                     std::uint32_t prime) {
  std::uint64_t residue = 0u;
  for (std::size_t i = n0.size(); i-- > 0u;)
    residue = ((residue << 32u) + n0[i]) % prime;
  return static_cast<std::uint32_t>(residue);
}

std::vector<std::uint32_t> odd_primes(std::uint32_t limit) {
  std::vector<bool> composite(static_cast<std::size_t>(limit) + 1u, false);
  for (std::uint32_t p = 2u;
       static_cast<std::uint64_t>(p) * p <= limit; ++p) {
    if (composite[p]) continue;
    for (std::uint64_t m = static_cast<std::uint64_t>(p) * p;
         m <= limit; m += p)
      composite[static_cast<std::size_t>(m)] = true;
  }
  std::vector<std::uint32_t> result;
  for (std::uint32_t p = 3u; p <= limit; p += 2u)
    if (!composite[p]) result.push_back(p);
  return result;
}

void value_at_index(mpz_t output, const std::vector<std::uint32_t> &n0,
                    std::uint32_t index) {
  mpz_import(output, n0.size(), -1, sizeof(std::uint32_t), 0, 0, n0.data());
  mpz_add_ui(output, output, 2u * static_cast<unsigned long>(index));
}

std::string field_value_hex(const GoldenField &field, std::uint32_t index) {
  Mpz value;
  value_at_index(value.value, field.n0, index);
  return mpz_hex(value.value);
}

GoldenField load_golden_field(const std::filesystem::path &field_path,
                              const std::filesystem::path &composite_path) {
  require(lower_ascii(sha256_file(field_path)) == kGoldenFieldSha256,
          "golden P4FIELD SHA-256 mismatch");
  require(lower_ascii(sha256_file(composite_path)) == kGoldenCompositeSha256,
          "golden composite SHA-256 mismatch");
  const std::vector<std::uint8_t> field_bytes = read_binary(field_path);
  require(field_bytes.size() == sizeof(P4FieldHeader),
          "golden P4FIELD byte size mismatch");
  GoldenField result;
  std::memcpy(&result.header, field_bytes.data(), sizeof(result.header));
  require(std::memcmp(result.header.magic, "P4FIELD\0", 8u) == 0 &&
              result.header.version == 1u && result.header.bits == 512u &&
              result.header.rows == 65536u &&
              result.header.segment_rows == 65536u &&
              result.header.sieve_bound == 50000u &&
              (result.header.n0[0] & 1u) != 0u,
          "golden P4FIELD contract mismatch");
  require(hex_bytes(result.header.corpus, sizeof(result.header.corpus)) ==
              kGoldenCorpusDescriptorSha256,
          "golden P4FIELD corpus descriptor mismatch");
  result.n0.assign(std::begin(result.header.n0), std::end(result.header.n0));

  const std::vector<std::uint8_t> composite_bytes = read_binary(composite_path);
  require(composite_bytes.size() == 8192u,
          "golden composite byte size mismatch");
  const std::size_t word_count = (kGoldenRows + 31u) / 32u;
  std::vector<std::uint32_t> actual(word_count, 0u);
  std::memcpy(actual.data(), composite_bytes.data(),
              word_count * sizeof(std::uint32_t));
  std::vector<std::uint32_t> expected(word_count, 0u);
  for (std::uint32_t prime : odd_primes(result.header.sieve_bound)) {
    const std::uint32_t residue = mod_n0(result.n0, prime);
    const std::uint32_t inverse_two = (prime + 1u) / 2u;
    const std::uint32_t first = static_cast<std::uint32_t>(
        static_cast<std::uint64_t>(residue ? prime - residue : 0u) *
        inverse_two % prime);
    for (std::uint32_t index = first; index < kGoldenRows; index += prime)
      expected[index >> 5u] |= 1u << (index & 31u);
  }
  require(actual == expected,
          "golden composite bitmap is not the complete bound small-prime sieve");
  for (std::uint32_t index = 0u; index < kGoldenRows; ++index)
    if ((actual[index >> 5u] & (1u << (index & 31u))) == 0u)
      result.survivors.push_back(index);
  return result;
}

struct ExactVerdict {
  bool prime = false;
  std::uint32_t threshold = 0u;
};

std::unordered_map<std::uint32_t, ExactVerdict> exact_indices(
    frontier_pari::exact_runtime &pari, const GoldenField &field,
    const std::vector<std::uint32_t> &indices) {
  std::unordered_map<std::uint32_t, ExactVerdict> result;
  constexpr std::size_t kBatch = 128u;
  Mpz n0;
  mpz_import(n0.value, field.n0.size(), -1, sizeof(std::uint32_t), 0, 0,
             field.n0.data());
  const std::string n0_hex = mpz_hex(n0.value);
  for (std::size_t begin = 0u; begin < indices.size(); begin += kBatch) {
    const std::size_t end = std::min(indices.size(), begin + kBatch);
    std::ostringstream expression;
    expression << "my(N=" << n0_hex << ",V);[";
    for (std::size_t i = begin; i < end; ++i) {
      if (i != begin) expression << ',';
      expression << '[' << indices[i] << ",isprime(V=N+2*"
                 << indices[i] << ")]";
    }
    expression << ']';
    const std::vector<std::uint64_t> values =
        frontier_pari::exact_runtime::unsigned_integers(
            pari.evaluate(expression.str()));
    require(values.size() == 2u * (end - begin),
            "PARI exact batch response size mismatch");
    for (std::size_t i = 0u; i < end - begin; ++i) {
      const std::uint32_t requested = indices[begin + i];
      require(values[2u * i] == requested && values[2u * i + 1u] <= 1u,
              "PARI exact batch response identity mismatch");
      ExactVerdict verdict;
      verdict.prime = values[2u * i + 1u] == 1u;
      if (verdict.prime) {
        Mpz value;
        value_at_index(value.value, field.n0, requested);
        verdict.threshold = production_safe_close_threshold(value.value);
      }
      result.emplace(requested, verdict);
    }
  }
  require(result.size() == indices.size(),
          "PARI exact batch response duplicated an identity");
  return result;
}

std::vector<frontier_m19::verified_anchor> golden_partition_anchors(
    frontier_pari::exact_runtime &pari, const GoldenField &field,
    std::uint64_t *exact_anchor_calls, double *wall_seconds) {
  const auto started = std::chrono::steady_clock::now();
  Mpz n0;
  mpz_import(n0.value, field.n0.size(), -1, sizeof(std::uint32_t), 0, 0,
             field.n0.data());
  const std::string n0_hex = mpz_hex(n0.value);
  std::ostringstream boundary_expression;
  boundary_expression
      << "my(N=" << n0_hex
      << ",L,R);L=nextprime(N-1);while(!isprime(L),L=nextprime(L+1));"
      << "R=precprime(N+2*" << (kGoldenRows - 1u)
      << ");while(!isprime(R),R=precprime(R-1));"
      << "[(L-N)/2,isprime(L),(R-N)/2,isprime(R)]";
  const std::vector<std::uint64_t> boundary =
      frontier_pari::exact_runtime::unsigned_integers(
          pari.evaluate(boundary_expression.str()));
  require(boundary.size() == 4u && boundary[1] == 1u && boundary[3] == 1u &&
              boundary[0] < boundary[2] && boundary[2] < kGoldenRows,
          "PARI golden boundary anchors are invalid");
  std::vector<std::uint32_t> indices;
  indices.push_back(static_cast<std::uint32_t>(boundary[0]));
  for (std::uint64_t first = boundary[0] + kPartitionStride;
       first < boundary[2]; first += kPartitionStride) {
    std::ostringstream expression;
    expression << "my(N=" << n0_hex << ",P);P=nextprime(N+2*" << first
               << ");while(!isprime(P),P=nextprime(P+1));"
               << "[(P-N)/2,isprime(P)]";
    const std::vector<std::uint64_t> value =
        frontier_pari::exact_runtime::unsigned_integers(
            pari.evaluate(expression.str()));
    require(value.size() == 2u && value[1] == 1u &&
                value[0] <= std::numeric_limits<std::uint32_t>::max(),
            "PARI golden partition anchor is invalid");
    const std::uint32_t index = static_cast<std::uint32_t>(value[0]);
    if (index > indices.back() && index < boundary[2]) indices.push_back(index);
  }
  indices.push_back(static_cast<std::uint32_t>(boundary[2]));
  std::vector<frontier_m19::verified_anchor> anchors;
  anchors.reserve(indices.size());
  for (std::uint32_t index : indices) {
    Mpz value;
    value_at_index(value.value, field.n0, index);
    anchors.push_back({index, production_safe_close_threshold(value.value)});
  }
  *exact_anchor_calls += anchors.size();
  *wall_seconds += std::chrono::duration<double>(
      std::chrono::steady_clock::now() - started).count();
  return anchors;
}

using GapKey = std::pair<std::uint32_t, std::uint32_t>;

std::set<GapKey> retained_gaps_from_exact_map(
    const GoldenField &field,
    const std::vector<frontier_m19::verified_anchor> &boundary,
    const std::unordered_map<std::uint32_t, ExactVerdict> &verdicts) {
  require(boundary.size() >= 2u, "exact gap map needs two boundaries");
  std::map<std::uint32_t, std::uint32_t> primes;
  primes.emplace(boundary.front().index, boundary.front().safe_close_below_even);
  primes.emplace(boundary.back().index, boundary.back().safe_close_below_even);
  for (const auto &item : verdicts)
    if (item.second.prime) primes.emplace(item.first, item.second.threshold);
  std::set<GapKey> result;
  for (auto left = primes.begin(), right = std::next(left);
       right != primes.end(); ++left, ++right) {
    if (2u * static_cast<std::uint64_t>(right->first - left->first) >=
        left->second) {
      Mpz left_value;
      Mpz right_value;
      value_at_index(left_value.value, field.n0, left->first);
      value_at_index(right_value.value, field.n0, right->first);
      require(exact_merit_q48(left_value.value, right_value.value) >= kM19Q48,
              "production-safe candidate gap is below exact M19 merit");
      result.emplace(left->first, right->first);
    }
  }
  return result;
}

struct Accounting {
  std::uint64_t jobs = 0u;
  std::uint64_t abi_submit_bytes = 0u;
  std::uint64_t result_chunks = 0u;
  std::uint64_t abi_result_bytes = 0u;
  std::uint64_t raw_blockers = 0u;
  std::uint64_t output_full_chunks = 0u;
  std::uint64_t probes = 0u;
  std::uint64_t fermat_tests = 0u;
  std::uint64_t oracle_coordinates = 0u;
  std::uint64_t oracle_base2_tests = 0u;
  std::uint64_t exact_anchor_calls = 0u;
  std::uint64_t exact_candidate_calls = 0u;
  std::uint64_t fallback_positions = 0u;
  double oracle_wall_seconds = 0.0;
  double anchor_wall_seconds = 0.0;
  double wall_seconds = 0.0;
};

std::string accounting_json(const char *arm, const Accounting &value,
                            const char *transfer_scope) {
  std::ostringstream output;
  output << std::setprecision(12)
         << "{\"record\":\"accounting\",\"arm\":\"" << arm
         << "\",\"jobs\":" << value.jobs
         << ",\"probes\":" << value.probes
         << ",\"fermat_tests\":" << value.fermat_tests
         << ",\"exact_anchor_calls\":" << value.exact_anchor_calls
         << ",\"exact_candidate_calls\":" << value.exact_candidate_calls
         << ",\"fallback_positions\":" << value.fallback_positions
         << ",\"abi_submit_bytes\":" << value.abi_submit_bytes
         << ",\"result_chunks\":" << value.result_chunks
         << ",\"abi_result_bytes\":" << value.abi_result_bytes
         << ",\"raw_blockers\":" << value.raw_blockers
         << ",\"output_full_chunks\":" << value.output_full_chunks
         << ",\"oracle_coordinates\":" << value.oracle_coordinates
         << ",\"oracle_base2_tests\":" << value.oracle_base2_tests
         << ",\"transfer_scope\":\"" << transfer_scope
         << "\",\"internal_cuda_h2d_d2h\":\"UNAVAILABLE_IN_ABI_V2\""
         << ",\"oracle_wall_seconds\":" << value.oracle_wall_seconds
         << ",\"anchor_wall_seconds\":" << value.anchor_wall_seconds
         << ",\"wall_seconds\":" << value.wall_seconds << '}';
  return output.str();
}

int run_golden(const std::filesystem::path &field_path,
               const std::filesystem::path &composite_path,
               const std::filesystem::path &pari_path,
               const std::filesystem::path &receipt_path) {
  const std::string pari_sha256 = lower_ascii(sha256_file(pari_path));
  require(pari_sha256 == kPariDllSha256,
          "PARI exact runtime SHA-256 mismatch");
  Receipt receipt(receipt_path);
  receipt.line(
      "{\"record\":\"authority\",\"request\":\"R-20260822-016\","
      "\"mode\":\"GOLDEN_CPU_REPLAY\",\"merit_covered_disposition\":"
      "\"CERTIFIED_BELOW_TARGET_NEVER_EMPTY\",\"m19_adaptive_sha256\":"
      "\"" + std::string(kM19AdaptiveHeaderSha256) +
       "\",\"m19_multi_sha256\":\"" + kM19MultiHeaderSha256 +
       "\",\"minimum_merit_sha256\":\"" + kMinimumMeritHeaderSha256 +
       "\",\"golden_field_sha256\":\"" + kGoldenFieldSha256 +
       "\",\"golden_composite_sha256\":\"" + kGoldenCompositeSha256 +
       "\",\"golden_corpus_descriptor_sha256\":\"" +
       kGoldenCorpusDescriptorSha256 +
       "\",\"pari_sha256\":\"" + pari_sha256 +
       "\"}");

  const GoldenField field = load_golden_field(field_path, composite_path);
  frontier_pari::exact_runtime pari(pari_path);
  Accounting off;
  Accounting on;
  std::vector<frontier_m19::verified_anchor> anchors =
      golden_partition_anchors(pari, field, &on.exact_anchor_calls,
                               &on.anchor_wall_seconds);
  require(anchors.size() == 9u,
          "golden partition anchor inventory changed");
  for (const auto &anchor : anchors) {
    std::ostringstream identity;
    identity << "{\"record\":\"anchor_identity\",\"arm\":\"ON\"," 
             << "\"index\":" << anchor.index
             << ",\"value_hex\":\"" << field_value_hex(field, anchor.index)
             << "\",\"safe_close_below_even\":"
             << anchor.safe_close_below_even
             << ",\"endpoint_proof\":\"PARI_ISPRIME\"}";
    receipt.line(identity.str());
  }
  std::vector<std::uint32_t> survivors;
  for (std::uint32_t index : field.survivors)
    if (index > anchors.front().index && index < anchors.back().index)
      survivors.push_back(index);
  require(!survivors.empty(), "golden field has no bounded survivors");

  const auto off_started = std::chrono::steady_clock::now();
  std::vector<std::uint32_t> off_probables;
  off_probables.reserve(survivors.size());
  for (std::uint32_t index : survivors) {
    Mpz value;
    value_at_index(value.value, field.n0, index);
    const bool probable = fermat_base2(value.value);
    ++off.fermat_tests;
    if (probable) off_probables.push_back(index);
    std::ostringstream identity;
    identity << "{\"record\":\"survivor_identity\",\"arm\":\"OFF\","
             << "\"index\":" << index << ",\"value_hex\":\""
             << mpz_hex(value.value) << "\",\"base2_probable\":"
             << (probable ? "true" : "false") << '}';
    receipt.line(identity.str());
  }
  const auto off_exact = exact_indices(pari, field, off_probables);
  off.exact_candidate_calls = off_probables.size();
  off.raw_blockers = off_probables.size();
  off.jobs = 1u;
  off.abi_submit_bytes = sizeof(gm_gpu_job_v2);
  off.result_chunks = std::max<std::uint64_t>(
      1u, (off.raw_blockers + GM_GPU_V2_MAX_RECORDS_PER_RESULT - 1u) /
              GM_GPU_V2_MAX_RECORDS_PER_RESULT);
  off.output_full_chunks = off.result_chunks - 1u;
  off.abi_result_bytes = off.result_chunks * sizeof(gm_gpu_result_v2);
  off.wall_seconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - off_started).count();
  const std::vector<frontier_m19::verified_anchor> boundary{
      anchors.front(), anchors.back()};
  const std::set<GapKey> off_gaps =
      retained_gaps_from_exact_map(field, boundary, off_exact);

  const auto on_started = std::chrono::steady_clock::now();
  std::vector<frontier_m19::adaptive_prime_net> nets;
  for (std::size_t i = 1u; i < anchors.size(); ++i) {
    const auto first = std::upper_bound(survivors.begin(), survivors.end(),
                                        anchors[i - 1u].index);
    const auto last = std::lower_bound(survivors.begin(), survivors.end(),
                                       anchors[i].index);
    nets.emplace_back(std::vector<std::uint32_t>(first, last),
                      anchors[i - 1u], anchors[i]);
  }
  frontier_m19::multi_net_scheduler scheduler(std::move(nets));
  std::uint64_t rounds = 0u;
  while (!scheduler.complete()) {
    const std::vector<frontier_m19::routed_probe> probes =
        scheduler.schedule_ready(kProbeCapacity);
    require(!probes.empty(),
            "V11 scheduler stalled with no exact verdict in flight");
    require(rounds++ <= survivors.size() + anchors.size(),
            "V11 scheduler exceeded bounded golden work");
    std::vector<std::uint32_t> exact_waiting;
    for (const auto &routed : probes) {
      Mpz value;
      value_at_index(value.value, field.n0, routed.probe.index);
      const bool probable = fermat_base2(value.value);
      scheduler.apply_fermat_result(routed.probe.index, probable);
      if (probable) exact_waiting.push_back(routed.probe.index);
      ++on.jobs;  // Stable ABI projection: one narrow (row,offset) job.
      ++on.probes;
      ++on.fermat_tests;
      on.abi_submit_bytes += sizeof(gm_gpu_job_v2);
      on.abi_result_bytes += sizeof(gm_gpu_result_v2);
      ++on.result_chunks;
      if (probable) ++on.raw_blockers;
      std::ostringstream identity;
      identity << "{\"record\":\"probe_identity\",\"arm\":\"ON\","
               << "\"net_id\":" << routed.net_id
               << ",\"index\":" << routed.probe.index
               << ",\"left_anchor\":" << routed.probe.left_anchor
               << ",\"right_anchor\":" << routed.probe.right_anchor
               << ",\"value_hex\":\"" << mpz_hex(value.value)
               << "\",\"base2_probable\":"
               << (probable ? "true" : "false") << '}';
      receipt.line(identity.str());
    }
    if (!exact_waiting.empty()) {
      const auto verdicts = exact_indices(pari, field, exact_waiting);
      on.exact_candidate_calls += exact_waiting.size();
      for (std::uint32_t index : exact_waiting) {
        const ExactVerdict verdict = verdicts.at(index);
        scheduler.apply_exact_result(index, verdict.prime, verdict.threshold);
      }
    }
  }
  on.wall_seconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - on_started).count() +
      on.anchor_wall_seconds;
  std::set<GapKey> on_gaps;
  std::uint64_t deleted = 0u;
  for (std::size_t i = 0u; i < scheduler.net_count(); ++i) {
    const auto &net = scheduler.net(i);
    deleted += net.stats().fermat_tests_deleted_by_floor;
    for (const auto &gap : net.exact_gaps())
      on_gaps.emplace(gap.left_index, gap.right_index);
  }
  const std::uint64_t preverified_interior_anchors = anchors.size() - 2u;
  require(on.fermat_tests + deleted + preverified_interior_anchors ==
              survivors.size(),
          "golden ON survivor conservation failed");

  std::vector<GapKey> false_negatives;
  std::vector<GapKey> false_positives;
  std::set_difference(off_gaps.begin(), off_gaps.end(),
                      on_gaps.begin(), on_gaps.end(),
                      std::back_inserter(false_negatives));
  std::set_difference(on_gaps.begin(), on_gaps.end(),
                      off_gaps.begin(), off_gaps.end(),
                      std::back_inserter(false_positives));
  require(false_negatives.empty() && false_positives.empty(),
          "golden V11 retained-gap parity failed");
  require(off_gaps.count({kGoldenExpectedLeftIndex,
                          kGoldenExpectedRightIndex}) == 1u,
          "golden known-positive M19 gap disappeared");
  Mpz expected_left;
  Mpz expected_right;
  value_at_index(expected_left.value, field.n0, kGoldenExpectedLeftIndex);
  value_at_index(expected_right.value, field.n0, kGoldenExpectedRightIndex);
  require(mpz_text(expected_left.value) == kGoldenExpectedLeft &&
              mpz_text(expected_right.value) == kGoldenExpectedRight,
          "golden known-positive endpoint identity changed");
  require(on.fermat_tests < off.fermat_tests && deleted != 0u,
          "V11 golden replay did not delete any Fermat work");
  require(on.fallback_positions == 0u,
          "V11 golden replay unexpectedly used fallback");

  for (const GapKey &gap : on_gaps) {
    Mpz left;
    Mpz right;
    value_at_index(left.value, field.n0, gap.first);
    value_at_index(right.value, field.n0, gap.second);
    std::ostringstream identity;
    identity << "{\"record\":\"retained_gap\",\"left_index\":"
             << gap.first << ",\"right_index\":" << gap.second
             << ",\"left_decimal\":\"" << mpz_text(left.value)
             << "\",\"right_decimal\":\"" << mpz_text(right.value)
             << "\",\"gap\":" << (2u * (gap.second - gap.first))
             << ",\"merit_q48\":"
             << exact_merit_q48(left.value, right.value)
             << ",\"endpoint_proof\":\"PARI_ISPRIME\"}";
    receipt.line(identity.str());
  }
  receipt.line(accounting_json("OFF", off, "PROJECTED_STABLE_ABI_V2"));
  receipt.line(accounting_json("ON", on, "PROJECTED_STABLE_ABI_V2"));
  std::ostringstream terminal;
  terminal << "{\"record\":\"terminal\",\"status\":\"PASS\","
           << "\"false_negatives\":0,\"false_positives\":0,"
           << "\"retained_gaps\":" << on_gaps.size()
            << ",\"deleted_fermat_tests\":" << deleted
           << ",\"preverified_interior_anchors\":"
           << preverified_interior_anchors
           << ",\"survivor_conservation\":" << survivors.size()
           << ",\"rounds\":" << rounds
           << ",\"reopen_triggers\":[\"MULTISCALE_DOMAIN\","
           << "\"SHIFT512_MAPPING\",\"ABI_ARBITRARY_PROBE_VECTOR\"]}";
  receipt.line(terminal.str());

  std::cout << std::setprecision(12)
            << "gpu-crt-v11-probe-replay GOLDEN PASS"
            << " survivors=" << survivors.size()
            << " off_fermat=" << off.fermat_tests
            << " on_fermat=" << on.fermat_tests
            << " deleted=" << deleted
            << " exact_anchors=" << on.exact_anchor_calls
            << " off_exact=" << off.exact_candidate_calls
            << " on_exact=" << on.exact_candidate_calls
            << " retained=" << on_gaps.size()
            << " fn=0 fp=0 fallback=0"
            << " projected_jobs_off=" << off.jobs
            << " projected_jobs_on=" << on.jobs
            << " projected_abi_h2d_off=" << off.abi_submit_bytes
            << " projected_abi_h2d_on=" << on.abi_submit_bytes
            << " projected_abi_d2h_off=" << off.abi_result_bytes
            << " projected_abi_d2h_on=" << on.abi_result_bytes
            << " off_wall_s=" << off.wall_seconds
            << " on_wall_s=" << on.wall_seconds
            << " internal_cuda_transfer=UNAVAILABLE_ABI_V2\n";
  return EXIT_SUCCESS;
}

std::string copy_context_error(const gm_gpu_api_v2 *api,
                               gm_gpu_context_handle_v2 context) {
  if (api == nullptr || api->copy_last_error == nullptr)
    return "last-error API unavailable";
  char message[1024] = {};
  std::uint32_t bytes = 0u;
  const std::int32_t status = api->copy_last_error(
      context, message, sizeof(message), &bytes);
  if (status != GM_GPU_OK)
    return "last-error status=" + std::to_string(status);
  return bytes > 1u ? std::string(message) : std::string("no last error");
}

class ContextGuard {
 public:
  explicit ContextGuard(const gm_gpu_api_v2 *api) : api_(api) {}
  ~ContextGuard() {
    if (handle_ != nullptr && api_ != nullptr && api_->destroy_context != nullptr)
      api_->destroy_context(handle_);
  }
  gm_gpu_context_handle_v2 *output() { return &handle_; }
  gm_gpu_context_handle_v2 get() const { return handle_; }
  void close_checked() {
    require(handle_ != nullptr, "CUDA context is not open");
    const std::int32_t status = api_->destroy_context(handle_);
    require(status == GM_GPU_OK,
            "CUDA context destruction failed, status=" +
                std::to_string(status));
    handle_ = nullptr;
  }

 private:
  const gm_gpu_api_v2 *api_ = nullptr;
  gm_gpu_context_handle_v2 handle_ = nullptr;
};

struct RawBlocker {
  std::uint64_t hazard = 0u;
  std::uint32_t offset = 0u;
  std::string value_decimal;
  std::string value_hex;
};

struct RawJobResult {
  std::vector<RawBlocker> blockers;
  std::uint32_t terminal_resume = 0u;
};

std::uint32_t abi_job_row_count(const gm_gpu_job_v2 &job) {
  const std::uint32_t flags = job.crt_geometry.geometry_flags;
  if ((flags & GM_GPU_CRT_GEOMETRY_ROW_BATCH) == 0u)
    return 1u;
  const std::uint32_t rows =
      GM_GPU_CRT_GEOMETRY_DECODE_ROW_COUNT(flags);
  require(rows != 0u, "row-batch CRT job encoded zero rows");
  return rows;
}

gm_gpu_counters_v2 read_counters(const gm_gpu_api_v2 *api,
                                 gm_gpu_context_handle_v2 context,
                                 const char *phase) {
  gm_gpu_counters_v2 counters;
  init_abi(&counters);
  const std::int32_t status = api->get_counters(context, &counters);
  require(status == GM_GPU_OK &&
              counters.struct_size == sizeof(counters) &&
              counters.abi_version == GM_GPU_ABI_V2,
          std::string("stable DLL counter snapshot failed at ") + phase);
  require(counters.backend_errors == 0u,
          std::string("stable DLL backend error at ") + phase);
  return counters;
}

std::uint64_t counter_delta(std::uint64_t before,
                            std::uint64_t after,
                            const char *name) {
  require(after >= before,
          std::string("stable DLL counter regressed: ") + name);
  return after - before;
}

bool same_work_identity(const gm_gpu_work_id_v2 &left,
                        const gm_gpu_work_id_v2 &right) {
  return left.struct_size == sizeof(left) &&
         left.abi_version == GM_GPU_ABI_V2 &&
         left.generation == right.generation &&
         left.device_index == right.device_index &&
         left.mode == right.mode && left.shift == right.shift &&
         left.nonce == right.nonce &&
         left.exact_target == right.exact_target &&
         left.work_flags == right.work_flags && left.reserved0 == 0u &&
         std::memcmp(left.header_hash_words_le,
                     right.header_hash_words_le,
                     sizeof(left.header_hash_words_le)) == 0;
}

RawJobResult execute_raw_job(const gm_gpu_api_v2 *api,
                             gm_gpu_context_handle_v2 context,
                             const gm_gpu_job_v2 &job,
                             Accounting *accounting) {
  require((job.dispatch_flags &
           GM_GPU_JOB_ACCEPT_CRT_EMPTY_ROW_DECISIONS) == 0u,
          "merit probe attempted to negotiate EMPTY row decisions");
  require((job.dispatch_flags &
           (GM_GPU_JOB_ACCEPT_GMP630_PRP_BLOCKERS |
            GM_GPU_JOB_ACCEPT_COMPACT_CRT_OBSERVATIONS)) == 0u,
          "raw replay accidentally negotiated a filtered result format");
  const std::int32_t submit = api->submit_job(context, &job);
  require(submit == GM_GPU_OK,
          "raw CRT submission failed, status=" + std::to_string(submit) +
              " error=" + copy_context_error(api, context));
  ++accounting->jobs;
  accounting->abi_submit_bytes += sizeof(job);
  RawJobResult output;
  const std::uint32_t job_rows = abi_job_row_count(job);
  std::uint32_t expected_sequence = 0u;
  bool have_previous_blocker = false;
  std::uint64_t previous_hazard = 0u;
  std::uint32_t previous_offset = 0u;
  const auto deadline = std::chrono::steady_clock::now() +
                        std::chrono::seconds(60);
  bool terminal = false;
  while (!terminal) {
    require(std::chrono::steady_clock::now() < deadline,
            "raw CRT result timed out after 60 seconds");
    gm_gpu_result_v2 result;
    init_abi(&result);
    const std::int32_t status = api->poll_result(context, &result);
    if (status == GM_GPU_E_NO_RESULT) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
      continue;
    }
    require(status == GM_GPU_OK,
            "raw CRT poll failed, status=" + std::to_string(status));
    ++accounting->result_chunks;
    accounting->abi_result_bytes += sizeof(result);
    const std::uint32_t allowed_flags =
        GM_GPU_RESULT_FLAG_OUTPUT_FULL | GM_GPU_RESULT_FLAG_MORE |
        GM_GPU_RESULT_FLAG_TERMINAL;
    require(result.struct_size == sizeof(result) &&
                result.abi_version == GM_GPU_ABI_V2 &&
                same_work_identity(result.work, job.work) &&
                result.client_round_id == job.client_round_id &&
                result.hazard_index == job.crt_geometry.hazard_index &&
                result.chunk_sequence == expected_sequence++ &&
                result.scan_begin == job.crt_geometry.scan_begin &&
                result.tested_end == job.crt_geometry.scan_end &&
                result.resume_cursor == result.tested_end &&
                result.reserved0 == 0u &&
                (result.result_flags & ~allowed_flags) == 0u,
            "raw CRT result identity drift");
    require(result.candidate_count == 0u &&
                result.blocker_count <= GM_GPU_V2_MAX_RECORDS_PER_RESULT,
            "raw CRT result record counts are invalid");
    const bool more =
        (result.result_flags & GM_GPU_RESULT_FLAG_MORE) != 0u;
    const bool terminal_flag =
        (result.result_flags & GM_GPU_RESULT_FLAG_TERMINAL) != 0u;
    const bool output_full =
        (result.result_flags & GM_GPU_RESULT_FLAG_OUTPUT_FULL) != 0u;
    require(more != terminal_flag &&
                (!output_full ||
                 (more && result.blocker_count ==
                              GM_GPU_V2_MAX_RECORDS_PER_RESULT)),
            "raw CRT result MORE/TERMINAL/payload contract is invalid");
    if (output_full) ++accounting->output_full_chunks;
    accounting->raw_blockers += result.blocker_count;
    for (std::uint32_t i = 0u; i < result.blocker_count; ++i) {
      const gm_gpu_blocker_record_v2 &record = result.blockers[i];
      require(record.struct_size == sizeof(record) &&
                  record.abi_version == GM_GPU_ABI_V2 &&
                  record.generation == job.work.generation &&
                  record.device_index == job.work.device_index &&
                  record.mode == GM_GPU_MODE_CRT &&
                  record.shift == job.work.shift &&
                  record.nonce == job.work.nonce &&
                   record.client_round_id == job.client_round_id &&
                   record.hazard_index >= job.crt_geometry.hazard_index &&
                   record.hazard_index <
                       job.crt_geometry.hazard_index +
                           job_rows &&
                  record.blocker_offset >= job.crt_geometry.scan_begin &&
                   record.blocker_offset < job.crt_geometry.scan_end &&
                   record.scan_begin == result.scan_begin &&
                   record.tested_end == result.tested_end &&
                   record.resume_cursor == result.resume_cursor &&
                   canonical_nonzero_words(
                       record.blocker, GM_GPU_V2_MAX_CANDIDATE_WORDS) &&
                   (!have_previous_blocker ||
                    record.hazard_index > previous_hazard ||
                    (record.hazard_index == previous_hazard &&
                     record.blocker_offset > previous_offset)),
               "raw CRT blocker identity is invalid");
      Mpz base;
      Mpz step;
      Mpz expected;
      Mpz actual;
      import_words(base.value, job.base);
      import_words(step.value, job.step);
      mpz_set(expected.value, base.value);
      mpz_addmul_ui(expected.value, step.value,
                    static_cast<unsigned long>(record.hazard_index));
      mpz_add_ui(expected.value, expected.value, record.blocker_offset);
      import_words(actual.value, record.blocker);
      require(mpz_cmp(expected.value, actual.value) == 0,
              "raw CRT blocker integer reconstruction mismatch");
      output.blockers.push_back(
          {record.hazard_index, record.blocker_offset,
           mpz_text(actual.value), mpz_hex(actual.value)});
      previous_hazard = record.hazard_index;
      previous_offset = record.blocker_offset;
      have_previous_blocker = true;
    }
    if (result.result_kind == GM_GPU_RESULT_OBSERVATIONS) {
      require(more && !terminal_flag && result.backend_status == GM_GPU_OK,
              "raw CRT observation chunk is not MORE");
    } else {
      require(result.result_kind == GM_GPU_RESULT_ROUND_COMPLETE &&
                  result.backend_status == GM_GPU_OK &&
                  terminal_flag && !more && !output_full,
              "raw CRT terminal chunk is not a complete success");
      terminal = true;
      output.terminal_resume = result.resume_cursor;
    }
  }
  require(output.terminal_resume == job.crt_geometry.scan_end,
          "raw CRT terminal resume cursor did not close the requested scan");
  require(output.blockers.size() <= job.requested_candidate_budget,
          "raw CRT blocker stream exceeded the submitted budget");
  require(std::adjacent_find(
              output.blockers.begin(), output.blockers.end(),
              [](const RawBlocker &a, const RawBlocker &b) {
                return a.hazard == b.hazard && a.offset == b.offset;
              }) == output.blockers.end(),
          "raw CRT blocker stream duplicated an identity");
  return output;
}

void validate_counter_arm(const gm_gpu_counters_v2 &before,
                          const gm_gpu_counters_v2 &after,
                          const Accounting &accounting,
                          std::uint64_t expected_hazards,
                          std::uint64_t expected_sieve_positions,
                          std::uint64_t expected_blockers,
                          const char *arm) {
  const auto delta = [&](std::uint64_t first, std::uint64_t second,
                         const char *name) {
    return counter_delta(first, second,
                         (std::string(name) + "/" + arm).c_str());
  };
  require(delta(before.jobs_submitted, after.jobs_submitted,
                "jobs_submitted") == accounting.jobs &&
              delta(before.jobs_cancelled, after.jobs_cancelled,
                    "jobs_cancelled") == 0u &&
              delta(before.crt_hazards_dispatched,
                    after.crt_hazards_dispatched,
                    "crt_hazards_dispatched") == expected_hazards &&
              delta(before.crt_ranges_completed,
                    after.crt_ranges_completed,
                    "crt_ranges_completed") == expected_hazards &&
              delta(before.sieve_positions_tested,
                    after.sieve_positions_tested,
                    "sieve_positions_tested") == expected_sieve_positions &&
              delta(before.fermat_base2_tests,
                    after.fermat_base2_tests,
                    "fermat_base2_tests") == accounting.fermat_tests &&
              delta(before.fermat_base2_positive,
                    after.fermat_base2_positive,
                    "fermat_base2_positive") == expected_blockers &&
              delta(before.candidate_records_emitted,
                    after.candidate_records_emitted,
                    "candidate_records_emitted") == 0u &&
              delta(before.blocker_records_emitted,
                    after.blocker_records_emitted,
                    "blocker_records_emitted") == accounting.raw_blockers &&
              delta(before.stale_results_observed,
                    after.stale_results_observed,
                    "stale_results_observed") == 0u &&
              delta(before.stale_jobs_rejected,
                    after.stale_jobs_rejected,
                    "stale_jobs_rejected") == 0u &&
              delta(before.output_full_events,
                    after.output_full_events,
                    "output_full_events") == accounting.output_full_chunks &&
              delta(before.result_chunks_emitted,
                    after.result_chunks_emitted,
                    "result_chunks_emitted") == accounting.result_chunks &&
              delta(before.terminal_results_emitted,
                    after.terminal_results_emitted,
                    "terminal_results_emitted") == accounting.jobs &&
              delta(before.backend_errors, after.backend_errors,
                    "backend_errors") == 0u,
          std::string("stable DLL ABI counter conservation failed for ") + arm);
}

GpuCrtJobRequest canonical_request(std::uint64_t round_id,
                                   std::uint64_t hazard,
                                   std::uint32_t rows,
                                   std::uint32_t scan_begin,
                                   std::uint32_t scan_end,
                                   const LittleEndianWords &modulus,
                                   const LittleEndianWords &offset) {
  GpuCrtJobRequest request;
  request.client_round_id = round_id;
  request.candidate_budget =
      static_cast<std::uint64_t>(rows) * (scan_end - scan_begin);
  request.row_count = rows;
  request.row_batch = rows > 1u;
  request.round.generation = 1u;
  request.round.device_index = 0u;
  request.round.hazard_index = hazard;
  request.round.scan_begin = scan_begin;
  request.round.scan_end = scan_end;
  request.crt_modulus = modulus;
  request.crt_offset = offset;
  request.accept_gmp630_prp_blockers = false;
  request.accept_compact_crt_observations = false;
  request.accept_crt_empty_row_decisions = false;
  request.cancellable = false;
  return request;
}

struct CanonicalNetMapping {
  std::uint32_t net_id = 0u;
  std::uint64_t hazard = 0u;
  std::int64_t left_offset = 0;
  std::int64_t right_offset = 0;
  std::uint32_t global_left = 0u;
  std::uint32_t global_right = 0u;
  std::string left_decimal;
  std::string right_decimal;
  std::uint32_t left_threshold = 0u;
  std::uint32_t right_threshold = 0u;
};

std::int64_t signed_delta_i64(mpz_srcptr value, mpz_srcptr origin) {
  Mpz delta;
  mpz_sub(delta.value, value, origin);
  require(mpz_fits_slong_p(delta.value) != 0,
          "PARI boundary offset does not fit signed long");
  return static_cast<std::int64_t>(mpz_get_si(delta.value));
}

bool pari_isprime(frontier_pari::exact_runtime &pari,
                  const std::string &decimal) {
  const std::vector<std::uint64_t> result =
      frontier_pari::exact_runtime::unsigned_integers(
          pari.evaluate("isprime(" + decimal + ")"));
  require(result.size() == 1u && result[0] <= 1u,
          "PARI isprime response is invalid");
  return result[0] == 1u;
}

CanonicalNetMapping canonical_boundary(
    frontier_pari::exact_runtime &pari, mpz_srcptr row,
    std::uint32_t net_id, std::uint64_t hazard,
    Accounting *accounting) {
  const auto started = std::chrono::steady_clock::now();
  const std::string row_decimal = mpz_text(row);
  std::ostringstream expression;
  expression << "my(S=" << row_decimal
             << ",L,R);L=precprime(S+" << kCanonicalScanBegin
             << "-1);while(!isprime(L),L=precprime(L-1));"
             << "R=nextprime(S+" << kCanonicalScanEnd
             << ");while(!isprime(R),R=nextprime(R+1));"
             << "[L,isprime(L),R,isprime(R)]";
  const std::string encoded = pari.evaluate(expression.str());
  // Boundary integers exceed uint64, so parse the bracket with GMP by
  // splitting its two exact decimal values around the proof bits.
  std::vector<std::string> integers;
  for (std::size_t cursor = 0u; cursor < encoded.size();) {
    if (encoded[cursor] < '0' || encoded[cursor] > '9') {
      ++cursor;
      continue;
    }
    const std::size_t begin = cursor;
    while (cursor < encoded.size() && encoded[cursor] >= '0' &&
           encoded[cursor] <= '9')
      ++cursor;
    integers.push_back(encoded.substr(begin, cursor - begin));
  }
  require(integers.size() == 4u && integers[1] == "1" && integers[3] == "1",
          "PARI canonical boundary response is invalid");
  Mpz left;
  Mpz right;
  set_text(left.value, integers[0], 10);
  set_text(right.value, integers[2], 10);
  const std::int64_t left_offset = signed_delta_i64(left.value, row);
  const std::int64_t right_offset = signed_delta_i64(right.value, row);
  require(mpz_even_p(row) != 0 &&
              left_offset % 2 != 0 && right_offset % 2 != 0 &&
              left_offset < static_cast<std::int64_t>(kCanonicalScanBegin) &&
              right_offset >= static_cast<std::int64_t>(kCanonicalScanEnd) &&
              ((right_offset - left_offset) & 1) == 0 &&
              right_offset > left_offset,
          "PARI canonical boundaries do not cover the full scan");
  const std::uint64_t coordinate_span =
      static_cast<std::uint64_t>(right_offset - left_offset) / 2u;
  require(coordinate_span < 90000u,
          "canonical boundary span exceeds isolated net band");
  CanonicalNetMapping mapping;
  mapping.net_id = net_id;
  mapping.hazard = hazard;
  mapping.left_offset = left_offset;
  mapping.right_offset = right_offset;
  mapping.global_left = net_id * 100000u;
  mapping.global_right =
      mapping.global_left + static_cast<std::uint32_t>(coordinate_span);
  mapping.left_decimal = integers[0];
  mapping.right_decimal = integers[2];
  mapping.left_threshold = production_safe_close_threshold(left.value);
  mapping.right_threshold = production_safe_close_threshold(right.value);
  ++accounting->exact_anchor_calls;
  ++accounting->exact_anchor_calls;
  accounting->anchor_wall_seconds += std::chrono::duration<double>(
      std::chrono::steady_clock::now() - started).count();
  return mapping;
}

std::uint32_t canonical_global_index(const CanonicalNetMapping &mapping,
                                     std::int64_t absolute_offset) {
  require(absolute_offset > mapping.left_offset &&
              absolute_offset < mapping.right_offset &&
              ((absolute_offset - mapping.left_offset) & 1) == 0,
          "canonical probe offset is outside its exact net");
  return mapping.global_left + static_cast<std::uint32_t>(
      (absolute_offset - mapping.left_offset) / 2);
}

std::int64_t canonical_absolute_offset(const CanonicalNetMapping &mapping,
                                       std::uint32_t global_index) {
  require(global_index >= mapping.global_left &&
              global_index <= mapping.global_right,
          "canonical global index is outside its exact net");
  return mapping.left_offset +
      2 * static_cast<std::int64_t>(global_index - mapping.global_left);
}

std::set<std::pair<std::string, std::string>> canonical_retained_gaps(
    const CanonicalNetMapping &mapping,
    const std::vector<RawBlocker> &blockers,
    frontier_pari::exact_runtime &pari,
    Accounting *accounting,
    Receipt *receipt,
    std::set<std::pair<std::uint64_t, std::uint32_t>> *exact_prime_keys) {
  std::map<std::int64_t, std::pair<std::string, std::uint32_t>> primes;
  primes.emplace(mapping.left_offset,
                 std::make_pair(mapping.left_decimal,
                                mapping.left_threshold));
  primes.emplace(mapping.right_offset,
                 std::make_pair(mapping.right_decimal,
                                mapping.right_threshold));
  for (const RawBlocker &blocker : blockers) {
    if (blocker.hazard != mapping.hazard) continue;
    const bool prime = pari_isprime(pari, blocker.value_decimal);
    ++accounting->exact_candidate_calls;
    if (receipt != nullptr) {
      std::ostringstream identity;
      identity << "{\"record\":\"dll_survivor_identity\",\"arm\":\"OFF\","
               << "\"hazard\":" << blocker.hazard
               << ",\"offset\":" << blocker.offset
               << ",\"value_decimal\":\"" << blocker.value_decimal
               << "\",\"value_hex\":\"" << blocker.value_hex
               << "\",\"pari_isprime\":"
               << (prime ? "true" : "false") << '}';
      receipt->line(identity.str());
    }
    if (!prime) continue;
    if (exact_prime_keys != nullptr)
      exact_prime_keys->emplace(blocker.hazard, blocker.offset);
    Mpz value;
    set_text(value.value, blocker.value_decimal, 10);
    primes.emplace(static_cast<std::int64_t>(blocker.offset),
                   std::make_pair(blocker.value_decimal,
                                  production_safe_close_threshold(value.value)));
  }
  std::set<std::pair<std::string, std::string>> result;
  for (auto left = primes.begin(), right = std::next(left);
       right != primes.end(); ++left, ++right) {
    const std::uint64_t span =
        static_cast<std::uint64_t>(right->first - left->first);
    if (span >= left->second.second)
      result.emplace(left->second.first, right->second.first);
  }
  return result;
}

int run_canonical_oracle(const std::filesystem::path &receipt_path) {
  Receipt receipt(receipt_path);
  receipt.line(
      "{\"record\":\"authority\",\"request\":\"R-20260822-016\"," 
      "\"mode\":\"CANONICAL_INDEPENDENT_ORACLE\"," 
      "\"canonical_replay_source_sha256\":\"" +
      std::string(kCanonicalReplaySourceSha256) +
      "\",\"predicate\":\"CPU_GMP_EXHAUSTIVE_EULER_JACOBI_BASE2\"}");
  Mpz primorial;
  Mpz crt_offset;
  set_text(primorial.value, kPrimorial, 10);
  set_text(crt_offset.value, kCrtOffset, 10);
  const LittleEndianWords modulus_words = export_words(primorial.value);
  const LittleEndianWords offset_words = export_words(crt_offset.value);
  GpuWork work;
  work.generation = 1u;
  work.device_index = 0u;
  work.mode = GpuMiningMode::kGpuCrt;
  work.shift = kCanonicalShift;
  work.target = kCanonicalTarget;
  work.search_target_q48 = 0u;
  work.nonce = kCanonicalNonce;
  std::copy(std::begin(kHashWords), std::end(kHashWords),
            work.header_hash_words_le.begin());
  const GpuCrtJobRequest request = canonical_request(
      1u, kCanonicalWinningRow, kCanonicalRows,
      kCanonicalScanBegin, kCanonicalScanEnd,
      modulus_words, offset_words);
  const gm_gpu_job_v2 job = build_gpu_crt_job(work, request);
  Mpz base;
  import_words(base.value, job.base);
  std::array<std::vector<std::uint32_t>, kCanonicalRows> positives;
  std::uint64_t coordinates = 0u;
  std::uint64_t base2_tests = 0u;
  const auto started = std::chrono::steady_clock::now();
  for (std::uint32_t row_slot = 0u; row_slot < kCanonicalRows; ++row_slot) {
    const std::uint64_t hazard = kCanonicalWinningRow + row_slot;
    Mpz row;
    mpz_set(row.value, base.value);
    mpz_addmul_ui(row.value, primorial.value,
                  static_cast<unsigned long>(hazard));
    require(mpz_even_p(row.value) != 0,
            "canonical oracle row is not even");
    for (std::uint32_t offset = kCanonicalScanBegin;
         offset < kCanonicalScanEnd; ++offset) {
      ++coordinates;
      if ((offset & 1u) == 0u) continue;
      ++base2_tests;
      Mpz candidate;
      mpz_set(candidate.value, row.value);
      mpz_add_ui(candidate.value, candidate.value, offset);
      if (!euler_jacobi_base2(candidate.value)) continue;
      positives[row_slot].push_back(offset);
      std::ostringstream identity;
      identity << "{\"record\":\"canonical_oracle_survivor_identity\"," 
               << "\"hazard\":" << hazard << ",\"offset\":" << offset
               << ",\"value_decimal\":\"" << mpz_text(candidate.value)
               << "\",\"value_hex\":\"" << mpz_hex(candidate.value)
               << "\"}";
      receipt.line(identity.str());
    }
  }
  const double wall_seconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - started).count();
  require(positives[0].empty(),
          "canonical independent oracle row 2440 is no longer empty");
  require(!positives[1].empty() &&
              positives[1].front() == kCanonicalSecondRowFirstPositive,
          "canonical independent oracle row 2441 witness drifted");
  Mpz witness;
  import_words(witness.value, job.base);
  mpz_addmul_ui(witness.value, primorial.value,
                static_cast<unsigned long>(kCanonicalWinningRow + 1u));
  mpz_add_ui(witness.value, witness.value,
             kCanonicalSecondRowFirstPositive);
  require(mpz_probab_prime_p(witness.value, 25) > 0,
          "canonical independent oracle witness lost its GMP PRP verdict");
  std::ostringstream terminal;
  terminal << std::setprecision(12)
           << "{\"record\":\"terminal\",\"status\":\"PASS\"," 
           << "\"coordinates\":" << coordinates
           << ",\"base2_tests\":" << base2_tests
           << ",\"row2440_positives\":0,\"row2441_positives\":"
           << positives[1].size()
           << ",\"row2441_first_positive\":"
           << positives[1].front()
           << ",\"witness_proof\":\"GMP25_PRP_NOT_EXACT\"," 
           << "\"wall_seconds\":" << wall_seconds << '}';
  receipt.line(terminal.str());
  std::cout << std::setprecision(12)
            << "gpu-crt-v11-probe-replay ORACLE PASS coordinates="
            << coordinates << " base2_tests=" << base2_tests
            << " row2440_positives=0 row2441_positives="
            << positives[1].size() << " row2441_first_positive="
            << positives[1].front() << " wall_s=" << wall_seconds << '\n';
  return EXIT_SUCCESS;
}

int run_dll(const std::filesystem::path &dll_path,
            const std::string &expected_dll_sha256,
            const std::filesystem::path &pari_path,
            const std::filesystem::path &receipt_path) {
  Receipt receipt(receipt_path);
  const std::string dll_sha256 = lower_ascii(sha256_file(dll_path));
  const std::string pari_sha256 = lower_ascii(sha256_file(pari_path));
  if (!expected_dll_sha256.empty())
    require(dll_sha256 == lower_ascii(expected_dll_sha256),
            "stable CUDA DLL SHA-256 mismatch");
  require(pari_sha256 == kPariDllSha256,
          "PARI exact runtime SHA-256 mismatch");
  receipt.line(
      "{\"record\":\"authority\",\"request\":\"R-20260822-016\","
      "\"mode\":\"STABLE_DLL_CANONICAL\",\"dll_sha256\":\"" +
      dll_sha256 +
       "\",\"canonical_replay_source_sha256\":\"" +
       kCanonicalReplaySourceSha256 +
       "\",\"pari_sha256\":\"" + pari_sha256 +
       "\",\"off_oracle\":\"CPU_GMP_EXHAUSTIVE_EULER_JACOBI_BASE2\"" +
       "\",\"merit_covered_disposition\":"
      "\"CERTIFIED_BELOW_TARGET_NEVER_EMPTY\"}");

  Mpz primorial;
  Mpz crt_offset;
  set_text(primorial.value, kPrimorial, 10);
  set_text(crt_offset.value, kCrtOffset, 10);
  const LittleEndianWords modulus_words = export_words(primorial.value);
  const LittleEndianWords offset_words = export_words(crt_offset.value);

  GpuWork work;
  work.generation = 1u;
  work.device_index = 0u;
  work.mode = GpuMiningMode::kGpuCrt;
  work.shift = kCanonicalShift;
  work.target = kCanonicalTarget;
  work.search_target_q48 = 0u;
  work.nonce = kCanonicalNonce;
  std::copy(std::begin(kHashWords), std::end(kHashWords),
            work.header_hash_words_le.begin());

  const std::uint64_t capabilities =
      GM_GPU_CAP_EXECUTOR | GM_GPU_CAP_COUNTERS | GM_GPU_CAP_GPU_CRT |
      GM_GPU_CAP_GPU_CRT_ROW_BATCH;
  GpuExecutorLoader loader;
  std::string error;
  require(loader.load(dll_path.wstring(), capabilities, false, &error),
          error.empty() ? "stable CUDA DLL did not load" : error);
  const gm_gpu_api_v2 *api = loader.api();
  require(api != nullptr, "stable CUDA DLL returned no ABI-v2 API");
  gm_gpu_device_info_v2 device;
  init_abi(&device);
  require(api->enumerate_devices(0u, &device) == GM_GPU_OK,
          "isolated CUDA device zero did not enumerate");
  gm_gpu_context_create_v2 create;
  init_abi(&create);
  create.device_index = 0u;
  create.requested_mode = GM_GPU_MODE_CRT;
  create.maximum_inflight_jobs = 1u;
  create.required_capabilities = capabilities;
  ContextGuard context(api);
  const std::int32_t create_status = api->create_context(&create,
                                                         context.output());
  require(create_status == GM_GPU_OK,
          "stable CUDA context creation failed, status=" +
              std::to_string(create_status));
  frontier_pari::exact_runtime pari(pari_path);

  Accounting off;
  Accounting on;
  const gm_gpu_counters_v2 counters_before =
      read_counters(api, context.get(), "before OFF");
  const auto off_started = std::chrono::steady_clock::now();
  const GpuCrtJobRequest full_request = canonical_request(
      1u, kCanonicalWinningRow, kCanonicalRows,
      kCanonicalScanBegin, kCanonicalScanEnd,
      modulus_words, offset_words);
  const gm_gpu_job_v2 full_job = build_gpu_crt_job(work, full_request);
  const RawJobResult full = execute_raw_job(api, context.get(), full_job, &off);
  const gm_gpu_counters_v2 counters_after_off =
      read_counters(api, context.get(), "after OFF");
  require(counter_delta(counters_before.jobs_submitted,
                        counters_after_off.jobs_submitted,
                        "jobs_submitted/OFF") == off.jobs,
          "stable DLL OFF job accounting disagrees with executor counters");
  off.fermat_tests = counter_delta(counters_before.fermat_base2_tests,
                                   counters_after_off.fermat_base2_tests,
                                   "fermat_base2_tests/OFF");
  validate_counter_arm(
      counters_before, counters_after_off, off, kCanonicalRows,
      static_cast<std::uint64_t>(kCanonicalRows) *
          (kCanonicalScanEnd - kCanonicalScanBegin),
      full.blockers.size(), "OFF");

  Mpz base;
  import_words(base.value, full_job.base);
  const auto oracle_started = std::chrono::steady_clock::now();
  std::vector<RawBlocker> oracle_blockers;
  oracle_blockers.reserve(full.blockers.size());
  for (std::uint32_t row_slot = 0u; row_slot < kCanonicalRows; ++row_slot) {
    const std::uint64_t hazard = kCanonicalWinningRow + row_slot;
    Mpz row;
    mpz_set(row.value, base.value);
    mpz_addmul_ui(row.value, primorial.value,
                  static_cast<unsigned long>(hazard));
    require(mpz_even_p(row.value) != 0,
            "canonical independent OFF row is not even");
    for (std::uint32_t offset = kCanonicalScanBegin;
         offset < kCanonicalScanEnd; ++offset) {
      ++off.oracle_coordinates;
      if ((offset & 1u) == 0u) continue;
      ++off.oracle_base2_tests;
      Mpz candidate;
      mpz_set(candidate.value, row.value);
      mpz_add_ui(candidate.value, candidate.value, offset);
      if (!euler_jacobi_base2(candidate.value)) continue;
      oracle_blockers.push_back(
          {hazard, offset, mpz_text(candidate.value), mpz_hex(candidate.value)});
      std::ostringstream identity;
      identity << "{\"record\":\"dll_independent_survivor_identity\"," 
               << "\"arm\":\"OFF\",\"hazard\":" << hazard
               << ",\"offset\":" << offset
               << ",\"value_decimal\":\"" << mpz_text(candidate.value)
               << "\",\"value_hex\":\"" << mpz_hex(candidate.value)
               << "\",\"base2_probable\":true}";
      receipt.line(identity.str());
    }
  }
  off.oracle_wall_seconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - oracle_started).count();
  require(off.oracle_coordinates ==
              static_cast<std::uint64_t>(kCanonicalRows) *
                  (kCanonicalScanEnd - kCanonicalScanBegin) &&
              off.oracle_base2_tests * 2u == off.oracle_coordinates,
          "canonical independent OFF coordinate conservation failed");
  std::map<std::pair<std::uint64_t, std::uint32_t>,
           std::pair<std::string, std::string>> oracle_by_key;
  for (const RawBlocker &blocker : oracle_blockers) {
    oracle_by_key.emplace(
        std::make_pair(blocker.hazard, blocker.offset),
        std::make_pair(blocker.value_decimal, blocker.value_hex));
  }
  std::set<std::pair<std::uint64_t, std::uint32_t>> dll_blocker_keys;
  for (const RawBlocker &blocker : full.blockers) {
    const auto key = std::make_pair(blocker.hazard, blocker.offset);
    const auto found = oracle_by_key.find(key);
    require(found != oracle_by_key.end() &&
                found->second.first == blocker.value_decimal &&
                found->second.second == blocker.value_hex,
            "stable DLL emitted a blocker outside the independent OFF oracle");
    dll_blocker_keys.insert(key);
  }
  std::vector<CanonicalNetMapping> mappings;
  for (std::uint32_t row_slot = 0u; row_slot < kCanonicalRows; ++row_slot) {
    Mpz row;
    mpz_set(row.value, base.value);
    mpz_addmul_ui(row.value, primorial.value,
                  static_cast<unsigned long>(kCanonicalWinningRow + row_slot));
    mappings.push_back(canonical_boundary(
        pari, row.value, row_slot,
        kCanonicalWinningRow + row_slot, &on));
  }
  for (const CanonicalNetMapping &mapping : mappings) {
    for (bool left : {true, false}) {
      std::ostringstream identity;
      identity << "{\"record\":\"dll_anchor_identity\",\"arm\":\"ON\"," 
               << "\"net_id\":" << mapping.net_id
               << ",\"hazard\":" << mapping.hazard
               << ",\"side\":\"" << (left ? "LEFT" : "RIGHT")
               << "\",\"offset\":"
               << (left ? mapping.left_offset : mapping.right_offset)
               << ",\"global_index\":"
               << (left ? mapping.global_left : mapping.global_right)
               << ",\"value_decimal\":\""
               << (left ? mapping.left_decimal : mapping.right_decimal)
               << "\",\"safe_close_below_even\":"
               << (left ? mapping.left_threshold : mapping.right_threshold)
               << ",\"endpoint_proof\":\"PARI_ISPRIME\"}";
      receipt.line(identity.str());
    }
  }
  std::set<std::pair<std::string, std::string>> off_gaps;
  std::set<std::pair<std::uint64_t, std::uint32_t>> oracle_exact_prime_keys;
  for (const CanonicalNetMapping &mapping : mappings) {
    const auto row_gaps = canonical_retained_gaps(
        mapping, oracle_blockers, pari, &off, &receipt,
        &oracle_exact_prime_keys);
    off_gaps.insert(row_gaps.begin(), row_gaps.end());
  }
  require(std::includes(dll_blocker_keys.begin(), dll_blocker_keys.end(),
                        oracle_exact_prime_keys.begin(),
                        oracle_exact_prime_keys.end()),
          "stable DLL omitted an independently PARI-proven prime blocker");
  off.wall_seconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - off_started).count();

  const auto on_started = std::chrono::steady_clock::now();
  std::vector<frontier_m19::adaptive_prime_net> nets;
  std::unordered_map<std::uint32_t, std::size_t> mapping_by_global;
  std::uint64_t planned_coordinates = 0u;
  for (std::size_t slot = 0u; slot < mappings.size(); ++slot) {
    const CanonicalNetMapping &mapping = mappings[slot];
    std::vector<std::uint32_t> survivors;
    for (std::int64_t offset = kCanonicalScanBegin;
         offset < static_cast<std::int64_t>(kCanonicalScanEnd);
         offset += 2) {
      const std::uint32_t global = canonical_global_index(mapping, offset);
      survivors.push_back(global);
      mapping_by_global.emplace(global, slot);
    }
    planned_coordinates += survivors.size();
    nets.emplace_back(
        std::move(survivors),
        frontier_m19::verified_anchor{mapping.global_left,
                                      mapping.left_threshold},
        frontier_m19::verified_anchor{mapping.global_right,
                                      mapping.right_threshold});
  }
  frontier_m19::multi_net_scheduler scheduler(std::move(nets));
  std::uint64_t next_round_id = 2u;
  while (!scheduler.complete()) {
    const auto probes = scheduler.schedule_ready(64u);
    require(!probes.empty(), "canonical V11 multi-net scheduler stalled");
    for (const auto &routed : probes) {
      require(next_round_id < 10002u,
              "canonical V11 narrow-job safety bound reached");
      const auto found = mapping_by_global.find(routed.probe.index);
      require(found != mapping_by_global.end(),
              "canonical V11 probe lost its row mapping");
      const CanonicalNetMapping &mapping = mappings[found->second];
      const std::int64_t offset =
          canonical_absolute_offset(mapping, routed.probe.index);
      require(offset >= 0 &&
                  offset < std::numeric_limits<std::uint32_t>::max(),
              "canonical V11 probe offset is not ABI-representable");
      const std::uint32_t scan = static_cast<std::uint32_t>(offset);
      const GpuCrtJobRequest request = canonical_request(
          next_round_id++, mapping.hazard, 1u, scan, scan + 1u,
          modulus_words, offset_words);
      const gm_gpu_job_v2 job = build_gpu_crt_job(work, request);
      const RawJobResult raw = execute_raw_job(api, context.get(), job, &on);
      require(raw.blockers.size() <= 1u,
              "one-coordinate CRT probe returned multiple identities");
      const bool probable = !raw.blockers.empty();
      scheduler.apply_fermat_result(routed.probe.index, probable);
      ++on.probes;
      bool prime = false;
      std::string survivor_decimal;
      std::string survivor_hex;
      if (probable) {
        const RawBlocker &blocker = raw.blockers.front();
        require(blocker.hazard == mapping.hazard && blocker.offset == scan,
                "narrow CRT probe returned a foreign blocker");
        survivor_decimal = blocker.value_decimal;
        survivor_hex = blocker.value_hex;
        prime = pari_isprime(pari, survivor_decimal);
        ++on.exact_candidate_calls;
        std::uint32_t threshold = 0u;
        if (prime) {
          Mpz value;
          set_text(value.value, survivor_decimal, 10);
          threshold = production_safe_close_threshold(value.value);
        }
        scheduler.apply_exact_result(routed.probe.index, prime, threshold);
      }
      std::ostringstream identity;
      identity << "{\"record\":\"dll_probe_identity\",\"arm\":\"ON\","
               << "\"net_id\":" << routed.net_id
               << ",\"hazard\":" << mapping.hazard
               << ",\"offset\":" << scan
               << ",\"global_index\":" << routed.probe.index
               << ",\"base2_probable\":"
               << (probable ? "true" : "false");
      if (probable) {
        identity << ",\"value_decimal\":\"" << survivor_decimal
                 << "\",\"value_hex\":\"" << survivor_hex
                 << "\",\"pari_isprime\":"
                 << (prime ? "true" : "false");
      }
      identity << '}';
      receipt.line(identity.str());
    }
  }
  on.wall_seconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - on_started).count() +
      on.anchor_wall_seconds;

  std::set<std::pair<std::string, std::string>> on_gaps;
  std::uint64_t deleted = 0u;
  for (std::size_t slot = 0u; slot < scheduler.net_count(); ++slot) {
    const auto &net = scheduler.net(slot);
    deleted += net.stats().fermat_tests_deleted_by_floor;
    const CanonicalNetMapping &mapping = mappings[slot];
    for (const auto &gap : net.exact_gaps()) {
      const std::int64_t left_offset =
          canonical_absolute_offset(mapping, gap.left_index);
      const std::int64_t right_offset =
          canonical_absolute_offset(mapping, gap.right_index);
      Mpz row;
      mpz_set(row.value, base.value);
      mpz_addmul_ui(row.value, primorial.value,
                    static_cast<unsigned long>(mapping.hazard));
      Mpz left;
      Mpz right;
      mpz_set(left.value, row.value);
      mpz_set(right.value, row.value);
      if (left_offset >= 0)
        mpz_add_ui(left.value, left.value,
                   static_cast<unsigned long>(left_offset));
      else
        mpz_sub_ui(left.value, left.value,
                   static_cast<unsigned long>(-left_offset));
      if (right_offset >= 0)
        mpz_add_ui(right.value, right.value,
                   static_cast<unsigned long>(right_offset));
      else
        mpz_sub_ui(right.value, right.value,
                   static_cast<unsigned long>(-right_offset));
      on_gaps.emplace(mpz_text(left.value), mpz_text(right.value));
    }
  }
  require(on.probes + deleted == planned_coordinates,
          "stable DLL ON coordinate conservation failed");

  std::vector<std::pair<std::string, std::string>> false_negatives;
  std::vector<std::pair<std::string, std::string>> false_positives;
  std::set_difference(off_gaps.begin(), off_gaps.end(),
                      on_gaps.begin(), on_gaps.end(),
                      std::back_inserter(false_negatives));
  std::set_difference(on_gaps.begin(), on_gaps.end(),
                      off_gaps.begin(), off_gaps.end(),
                      std::back_inserter(false_positives));
  std::set<std::pair<std::string, std::string>> compared_gaps = off_gaps;
  compared_gaps.insert(on_gaps.begin(), on_gaps.end());
  for (const auto &gap : compared_gaps) {
    std::ostringstream comparison;
    comparison << "{\"record\":\"dll_retained_gap_comparison\"," 
               << "\"left_decimal\":\"" << gap.first
               << "\",\"right_decimal\":\"" << gap.second
               << "\",\"off_retained\":"
               << (off_gaps.count(gap) != 0u ? "true" : "false")
               << ",\"on_retained\":"
               << (on_gaps.count(gap) != 0u ? "true" : "false") << '}';
    receipt.line(comparison.str());
  }
  require(false_negatives.empty() && false_positives.empty(),
          "stable DLL canonical retained-gap parity failed");
  const gm_gpu_counters_v2 counters_after_on =
      read_counters(api, context.get(), "after ON");
  require(counter_delta(counters_after_off.jobs_submitted,
                        counters_after_on.jobs_submitted,
                        "jobs_submitted/ON") == on.jobs,
          "stable DLL ON job accounting disagrees with executor counters");
  on.fermat_tests = counter_delta(counters_after_off.fermat_base2_tests,
                                  counters_after_on.fermat_base2_tests,
                                  "fermat_base2_tests/ON");
  require(on.raw_blockers == on.exact_candidate_calls,
          "stable DLL ON raw blockers were not all resolved exactly");
  validate_counter_arm(counters_after_off, counters_after_on, on,
                       on.jobs, on.jobs, on.raw_blockers, "ON");
  require(deleted != 0u && on.probes < planned_coordinates &&
              on.fermat_tests < off.fermat_tests,
          "stable DLL V11 arm did not reduce exact scheduled/physical work");
  context.close_checked();
  receipt.line(accounting_json("OFF", off, "HOST_ABI_BYTES_EXACT"));
  receipt.line(accounting_json("ON", on, "HOST_ABI_BYTES_EXACT"));
  std::ostringstream terminal;
  terminal << "{\"record\":\"terminal\",\"status\":\"PASS\"," 
           << "\"false_negatives\":0,\"false_positives\":0,"
            << "\"fn_fp_reference\":\"INDEPENDENT_OFF_ORACLE\"," 
            << "\"retained_gaps\":" << on_gaps.size()
            << ",\"deleted_coordinates\":" << deleted
            << ",\"planned_coordinates\":" << planned_coordinates
            << ",\"off_oracle_coordinates\":" << off.oracle_coordinates
            << ",\"off_oracle_base2_tests\":"
            << off.oracle_base2_tests
            << ",\"off_oracle_euler_positives\":"
            << oracle_blockers.size()
            << ",\"off_oracle_exact_primes\":"
            << oracle_exact_prime_keys.size()
            << ",\"off_dll_post_sieve_blockers\":"
            << full.blockers.size()
           << ",\"internal_cuda_transfer\":\"UNAVAILABLE_IN_ABI_V2\","
           << "\"reopen_triggers\":[\"MULTISCALE_DOMAIN\","
           << "\"SHIFT512_MAPPING\",\"ABI_ARBITRARY_PROBE_VECTOR\"]}";
  receipt.line(terminal.str());
  std::cout << std::setprecision(12)
            << "gpu-crt-v11-probe-replay DLL PASS device=\""
            << device.device_name << "\" dll_sha256=" << dll_sha256
            << " off_jobs=" << off.jobs
            << " on_jobs=" << on.jobs
            << " off_blockers=" << full.blockers.size()
            << " on_probes=" << on.probes
            << " exact_anchors=" << on.exact_anchor_calls
            << " off_exact=" << off.exact_candidate_calls
            << " on_exact=" << on.exact_candidate_calls
            << " deleted=" << deleted
            << " retained=" << on_gaps.size()
            << " fn=0 fp=0 fallback=0"
            << " abi_h2d_off=" << off.abi_submit_bytes
            << " abi_h2d_on=" << on.abi_submit_bytes
            << " abi_d2h_off=" << off.abi_result_bytes
            << " abi_d2h_on=" << on.abi_result_bytes
            << " off_wall_s=" << off.wall_seconds
            << " on_wall_s=" << on.wall_seconds
            << " internal_cuda_transfer=UNAVAILABLE_ABI_V2\n";
  return EXIT_SUCCESS;
}

}  // namespace

int main(int argc, char **argv) {
  try {
    require(argc >= 2,
            "usage: gpu-crt-v11-probe-replay.exe oracle <receipt.jsonl|-> | "
            "golden <p4field> <composite> <pari.dll> <receipt.jsonl|-> | "
            "dll <cuda.dll> <expected-sha256|-> <pari.dll> "
            "<receipt.jsonl|->");
    const std::string mode = argv[1];
    if (mode == "oracle") {
      require(argc == 3, "oracle mode needs a receipt path or -");
      return run_canonical_oracle(
          std::string(argv[2]) == "-" ? std::filesystem::path{}
                                      : std::filesystem::path(argv[2]));
    }
    if (mode == "golden") {
      require(argc == 6,
              "golden mode needs p4field, composite, PARI and receipt");
      return run_golden(argv[2], argv[3], argv[4],
                        std::string(argv[5]) == "-"
                            ? std::filesystem::path{}
                            : std::filesystem::path(argv[5]));
    }
    if (mode == "dll") {
      require(argc == 6,
              "dll mode needs CUDA DLL, expected hash, PARI and receipt");
      return run_dll(argv[2], std::string(argv[3]) == "-" ? "" : argv[3],
                     argv[4], std::string(argv[5]) == "-"
                                  ? std::filesystem::path{}
                                  : std::filesystem::path(argv[5]));
    }
    fail("unknown mode: " + mode);
  } catch (const std::exception &exception) {
    std::cerr << "gpu-crt-v11-probe-replay FAIL: "
              << exception.what() << '\n';
    return EXIT_FAILURE;
  }
}

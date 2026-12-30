#include "../src/ResultJournal.h"
#include "../src/PoWCore/src/PoW.h"

#include <gmp.h>

#include <cstdio>
#include <cstdlib>
#include <atomic>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

const char kCanonicalAdder[] =
    "11075803506771372440142169088481305357296477016242075973487720415334734494835110710201695604147761993233522907674282822244679789148590146531574859310677649";
const char kCanonicalGapStart[] =
    "1376308976837530464587073788665080065994016834650061562069080947091344379564327409220029141560111550986107820068449905776363503071397440163668490040495220843597126580925426309607711984683760046883438410419603573676950032091202305681";

const std::uint64_t kTarget = UINT64_C(5881689389564030);
const std::uint64_t kMerit = UINT64_C(6837270315297335);
const std::uint32_t kNonce = 380u;
const std::uint16_t kShift = 512u;

void require(bool condition, const std::string &message) {
  if (!condition)
    throw std::runtime_error(message);
}

std::string field(const std::string &line, const std::string &name) {
  const std::string prefix = "\"" + name + "\":\"";
  const std::size_t begin = line.find(prefix);
  require(begin != std::string::npos, "missing field " + name);
  const std::size_t value_begin = begin + prefix.size();
  const std::size_t end = line.find('"', value_begin);
  require(end != std::string::npos, "unterminated field " + name);
  return line.substr(value_begin, end - value_begin);
}

std::uint64_t unsigned_field(const std::string &line,
                             const std::string &name) {
  const std::string prefix = "\"" + name + "\":";
  const std::size_t begin = line.find(prefix);
  require(begin != std::string::npos, "missing field " + name);
  const std::size_t value_begin = begin + prefix.size();
  const std::size_t end = line.find_first_not_of("0123456789", value_begin);
  require(end != value_begin, "invalid unsigned field " + name);
  return static_cast<std::uint64_t>(
      std::stoull(line.substr(value_begin, end - value_begin)));
}

}  // namespace

int main() {
  try {
    const char *path = "bin/result-journal-regression.jsonl";
    std::remove(path);
#ifdef _WIN32
    _putenv_s("GAPMINER_RESULT_JOURNAL", path);
#else
    setenv("GAPMINER_RESULT_JOURNAL", path, 1);
#endif

    const CrtGeometryIdentity identity = load_crt_geometry_identity(
        "crt/crt-22m-512s-761-verified.txt");
    require(identity.content_sha256 ==
                "6d04340bad9d805770a2e87511062b45283e8ba97c1eefe04134d5c84288a565",
            "verified CRT content identity changed");
    require(identity.n_primes == 74u && identity.size == 11319u &&
                identity.n_candidates == 761u,
            "verified CRT parsed tuple changed");
    require(identity.offset_sha256.size() == 64u &&
                identity.offset_decimal_digits > 0u,
            "verified CRT offset identity is incomplete");

    const char *mutated_crt_path = "bin/result-journal-mutated-crt.txt";
    {
      std::ifstream source("crt/crt-22m-512s-761-verified.txt",
                           std::ios::in | std::ios::binary);
      require(source.good(), "could not open CRT mutation source");
      const std::string bytes((std::istreambuf_iterator<char>(source)),
                              std::istreambuf_iterator<char>());
      std::ofstream mutated(mutated_crt_path,
                            std::ios::out | std::ios::binary | std::ios::trunc);
      require(mutated.good(), "could not create CRT mutation fixture");
      mutated << bytes << '\n';
      require(mutated.good(), "could not write CRT mutation fixture");
    }
    const CrtGeometryIdentity mutated_identity =
        load_crt_geometry_identity(mutated_crt_path);
    std::remove(mutated_crt_path);
    require(mutated_identity.n_primes == identity.n_primes &&
                mutated_identity.size == identity.size &&
                mutated_identity.n_candidates == identity.n_candidates &&
                mutated_identity.offset_sha256 == identity.offset_sha256,
            "non-semantic CRT mutation changed parsed tuple");
    require(mutated_identity.content_sha256 != identity.content_sha256 &&
                !same_crt_geometry(identity, mutated_identity),
            "changed CRT bytes retained the same executable identity");

    MiningRunIdentity run_identity;
    run_identity.mode = "GPU_CRT";
    run_identity.shift = kShift;
    run_identity.crt_geometry = identity;
    require(ResultJournal::instance().bind_run_identity(run_identity),
            "run identity durable bind failed");
    MiningRunIdentity stale_rebind = run_identity;
    stale_rebind.crt_geometry = mutated_identity;
    require(!ResultJournal::instance().bind_run_identity(stale_rebind),
            "stale CRT identity silently rebound an active journal");

    mpz_t adder;
    mpz_t gap_start;
    mpz_t shifted;
    mpz_t hash;
    mpz_inits(adder, gap_start, shifted, hash, nullptr);
    require(mpz_set_str(adder, kCanonicalAdder, 10) == 0,
            "invalid canonical adder");
    require(mpz_set_str(gap_start, kCanonicalGapStart, 10) == 0,
            "invalid canonical gap start");
    mpz_sub(shifted, gap_start, adder);
    require(mpz_divisible_2exp_p(shifted, kShift) != 0,
            "canonical start is not representable");
    mpz_fdiv_q_2exp(hash, shifted, kShift);

    PoW pow(hash, kShift, adder, kTarget, kNonce);
    require(pow.valid(), "canonical PoW rejected");
    require(pow.merit() == kMerit, "canonical merit changed");
    require(ResultJournal::instance().record_pow(
                "gpu_host_validated", pow, "gpu", 1),
            "first durable append failed");
    require(ResultJournal::instance().record_pow(
                "node_accepted_pending_canonical", pow, "rpc"),
            "second durable append failed");
    mpz_clears(hash, shifted, gap_start, adder, nullptr);

    std::atomic<bool> telemetry_ok(true);
    std::vector<std::thread> writers;
    for (int writer = 0; writer < 8; ++writer) {
      writers.emplace_back([writer, &telemetry_ok]() {
        MiningTelemetrySnapshot telemetry;
        telemetry.source = "gpu-crt";
        telemetry.device_index = 1;
        telemetry.physical_prp_per_second = 480000.0 + writer;
        telemetry.intervals_per_second = 19000.0 + writer;
        telemetry.legacy_pps = 25000.0 + writer;
        telemetry.elapsed_seconds = 60.0 + writer;
        telemetry.physical_prp_total = 1000000u + writer;
        telemetry.intervals_total = 40000u + writer;
        telemetry.host_pow_evaluation_attempts = 300u + writer;
        telemetry.target_eligible_pow_pre_stale = 4u;
        telemetry.candidate_plans_materialized = 301u + writer;
        telemetry.empty_rows_observed = 302u + writer;
        telemetry.empty_rows_forwarded_to_pow = 300u + writer;
        telemetry.submitted = 7u;
        telemetry.accepted = 6u;
        telemetry.rejected = 1u;
        telemetry.stale = 0u;
        telemetry.errors = 0u;
        if (!ResultJournal::instance().record_telemetry(telemetry))
          telemetry_ok.store(false);
      });
    }
    for (std::thread &writer : writers)
      writer.join();
    require(telemetry_ok.load(), "concurrent telemetry append failed");

    std::ifstream input(path, std::ios::binary);
    require(input.good(), "journal file was not created");
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(input, line))
      if (!line.empty())
        lines.push_back(line);
    require(lines.size() == 11u, "journal must contain exactly eleven events");
    for (std::size_t index = 0; index < lines.size(); ++index)
      require(unsigned_field(lines[index], "sequence") == index + 1u,
              "journal sequence is duplicated, missing, or out of order");
    require(lines[0].find("\"event\":\"run_start\"") != std::string::npos,
            "run-start provenance receipt missing");
    require(lines[0].find(identity.content_sha256) != std::string::npos &&
                lines[0].find("\"n_primes\":74") != std::string::npos &&
                lines[0].find("\"size\":11319") != std::string::npos &&
                lines[0].find("\"n_candidates\":761") != std::string::npos &&
                lines[0].find(identity.offset_sha256) != std::string::npos,
            "run-start CRT identity tuple is incomplete");
    require(field(lines[1], "result_id") == field(lines[2], "result_id"),
            "same proof produced different result ids");
    require(lines[1].find("\"merit_fixed\":\"6837270315297335\"") !=
                std::string::npos,
            "exact encoded merit missing");
    require(lines[1].find("\"gap_length\":12928") !=
                std::string::npos,
            "exact gap length missing");
    require(lines[1].find("\"shift\":512") != std::string::npos,
            "shift missing");
    require(lines[2].find("node_accepted_pending_canonical") !=
                std::string::npos,
            "node outcome missing");
    for (std::size_t index = 1; index < lines.size(); ++index) {
      require(lines[index].find(identity.content_sha256) != std::string::npos,
              "journal event lost bound CRT content identity");
      require(lines[index].find(identity.offset_sha256) != std::string::npos,
              "journal event lost bound CRT offset identity");
    }
    for (std::size_t index = 3; index < lines.size(); ++index) {
      require(lines[index].find("\"event\":\"mining_telemetry\"") !=
                  std::string::npos,
              "telemetry event missing");
      require(lines[index].find("\"source\":\"gpu-crt\"") !=
                  std::string::npos,
              "telemetry source missing");
      require(lines[index].find("\"host_pow_evaluation_attempts\":") !=
                  std::string::npos &&
                  lines[index].find("\"target_eligible_pow_pre_stale\":4") !=
                  std::string::npos &&
                  lines[index].find("\"candidate_plans_materialized\":") !=
                  std::string::npos &&
                  lines[index].find("\"empty_rows_observed\":") !=
                  std::string::npos &&
                  lines[index].find("\"empty_rows_forwarded_to_pow\":") !=
                  std::string::npos,
              "causal host-gate telemetry missing");
    }

    std::cout << "result-journal-regression PASS: durable proof events plus "
              << "bound CRT run/proof/snapshot identity, eight concurrent "
              << "telemetry writes, monotone sequence, "
              << "stable identity, exact M24.290863774813456 / gap 12928\n";
    return EXIT_SUCCESS;
  } catch (const std::exception &exception) {
    std::cerr << "result-journal-regression FAIL: "
              << exception.what() << '\n';
    return EXIT_FAILURE;
  }
}

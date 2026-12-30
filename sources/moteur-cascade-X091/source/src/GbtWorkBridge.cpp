/* Modern, private-lab-only getblocktemplate / submitblock bridge.
 * The production Gapcoin getwork path remains unchanged. */
#include "GbtWorkBridge.h"
#include "BlockHeader.h"
#include "ResultJournal.h"
#include "utils.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

#include <curl/curl.h>
#include <jansson.h>
#include <openssl/sha.h>

namespace {
using Bytes = std::vector<uint8_t>;
struct Job { Bytes coinbase; };
std::string rpc_auth;
std::string rpc_url;
std::string submit_response;
int rpc_timeout = 5;
std::atomic<uint32_t> extranonce(1);
std::mutex jobs_mutex;
std::map<std::string, Job> jobs;
std::deque<std::string> job_order;

void problem(const std::string& message) {
  log_str("private GBT: " + message, LOG_W);
  pthread_mutex_lock(&io_mutex);
  std::cout << get_time() << "private GBT: " << message << std::endl;
  pthread_mutex_unlock(&io_mutex);
}

void append_le(Bytes& out, uint64_t value, unsigned n) {
  for (unsigned i = 0; i < n; ++i) out.push_back(uint8_t(value >> (8 * i)));
}

void append_size(Bytes& out, uint64_t n) {
  if (n < 253) out.push_back(uint8_t(n));
  else if (n <= 0xffff) { out.push_back(253); append_le(out, n, 2); }
  else if (n <= 0xffffffffULL) { out.push_back(254); append_le(out, n, 4); }
  else { out.push_back(255); append_le(out, n, 8); }
}

int hex_digit(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  return -1;
}

bool decode_hex(const std::string& hex, Bytes& out) {
  if (hex.size() & 1) return false;
  out.clear(); out.reserve(hex.size() / 2);
  for (size_t i = 0; i < hex.size(); i += 2) {
    int high = hex_digit(hex[i]), low = hex_digit(hex[i + 1]);
    if (high < 0 || low < 0) return false;
    out.push_back(uint8_t((high << 4) | low));
  }
  return true;
}

std::string encode_hex(const Bytes& bytes) {
  static const char digits[] = "0123456789abcdef";
  std::string out; out.reserve(bytes.size() * 2);
  for (uint8_t byte : bytes) { out.push_back(digits[byte >> 4]); out.push_back(digits[byte & 15]); }
  return out;
}

Bytes double_sha(const Bytes& input) {
  uint8_t one[SHA256_DIGEST_LENGTH], two[SHA256_DIGEST_LENGTH];
  SHA256(input.data(), input.size(), one);
  SHA256(one, sizeof(one), two);
  return Bytes(two, two + sizeof(two));
}

size_t receive(char* ptr, size_t size, size_t count, void* context) {
  std::string* out = static_cast<std::string*>(context);
  const size_t bytes = size * count;
  if (bytes > 8 * 1024 * 1024 || out->size() > 8 * 1024 * 1024 - bytes) return 0;
  out->append(ptr, bytes);
  return bytes;
}

json_t* post(const std::string& payload) {
  CURL* curl = curl_easy_init();
  if (!curl) { problem("curl initialization failed"); return nullptr; }
  std::string response;
  struct curl_slist* headers = nullptr;
  headers = curl_slist_append(headers, "Content-Type: application/json");
  curl_easy_setopt(curl, CURLOPT_URL, rpc_url.c_str());
  curl_easy_setopt(curl, CURLOPT_USERPWD, rpc_auth.c_str());
  curl_easy_setopt(curl, CURLOPT_HTTPAUTH, CURLAUTH_BASIC);
  curl_easy_setopt(curl, CURLOPT_POST, 1L);
  curl_easy_setopt(curl, CURLOPT_POSTFIELDS, payload.c_str());
  curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE, long(payload.size()));
  curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, receive);
  curl_easy_setopt(curl, CURLOPT_WRITEDATA, &response);
  curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
  curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
  curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 0L);
  curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 5L);
  curl_easy_setopt(curl, CURLOPT_TIMEOUT, long(rpc_timeout));
  const CURLcode result = curl_easy_perform(curl);
  long status = 0;
  curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &status);
  curl_slist_free_all(headers);
  curl_easy_cleanup(curl);
  if (result != CURLE_OK) { problem(std::string("RPC transport failure: ") + curl_easy_strerror(result)); return nullptr; }
  json_error_t parse_error;
  json_t* root = json_loads(response.c_str(), 0, &parse_error);
  if (!root || !json_is_object(root)) { if (root) json_decref(root); problem("invalid RPC JSON response"); return nullptr; }
  json_t* error = json_object_get(root, "error");
  if (status != 200 || (error && !json_is_null(error))) {
    json_t* message = json_is_object(error) ? json_object_get(error, "message") : nullptr;
    problem("RPC HTTP " + std::to_string(status) + ": " +
            (json_is_string(message) ? std::string(json_string_value(message)) : "request rejected"));
    json_decref(root); return nullptr;
  }
  return root;
}

bool parse_bits(const std::string& text, uint64_t& bits) {
  if (text.empty() || text.size() > 16) return false;
  bits = 0;
  for (char c : text) { int nibble = hex_digit(c); if (nibble < 0) return false; bits = (bits << 4) | uint64_t(nibble); }
  return bits != 0;
}

void script_number(Bytes& out, uint64_t value) {
  if (value == 0) { out.push_back(0x00); return; }
  if (value <= 16) { out.push_back(uint8_t(0x50 + value)); return; }
  Bytes number;
  while (value) { number.push_back(uint8_t(value)); value >>= 8; }
  if (number.back() & 0x80) number.push_back(0);
  out.push_back(uint8_t(number.size()));
  out.insert(out.end(), number.begin(), number.end());
}

bool make_coinbase(json_t* template_result, uint64_t height, uint64_t value,
                   Bytes& plain, Bytes& full) {
  const char* payout_hex = std::getenv("GAPMINER_PRIVATE_COINBASE_SCRIPT_HEX");
  Bytes payout_script;
  if (!payout_hex || !decode_hex(payout_hex, payout_script) ||
      payout_script.empty() || payout_script.size() > 100 ||
      (payout_script.size() == 1 && payout_script.front() == 0x51)) {
    problem("private GBT requires a wallet-owned coinbase script; refusing OP_TRUE reward");
    return false;
  }
  Bytes script;
  script_number(script, height);
  json_t* aux = json_object_get(template_result, "coinbaseaux");
  if (aux && !json_is_object(aux)) return false;
  if (aux) {
    const char* key; json_t* item;
    json_object_foreach(aux, key, item) {
      if (!json_is_string(item)) return false;
      Bytes extra;
      if (!decode_hex(json_string_value(item), extra)) return false;
      script.insert(script.end(), extra.begin(), extra.end());
    }
  }
  // A distinct coinbase/merkle root gives every template its own cached block body.
  script.push_back(4);
  append_le(script, extranonce.fetch_add(1), 4);
  if (script.size() < 2 || script.size() > 100) return false;

  Bytes commitment;
  json_t* field = json_object_get(template_result, "default_witness_commitment");
  const bool witness = field && json_is_string(field);
  if (field && !witness) return false;
  if (witness && !decode_hex(json_string_value(field), commitment)) return false;
  if (witness && (commitment.size() != 38 || commitment[0] != 0x6a ||
                  commitment[1] != 0x24 || commitment[2] != 0xaa ||
                  commitment[3] != 0x21 || commitment[4] != 0xa9 ||
                  commitment[5] != 0xed)) return false;

  Bytes core;
  append_size(core, 1);                   // one coinbase input
  core.insert(core.end(), 32, 0);        // null outpoint hash
  append_le(core, 0xffffffff, 4);       // coinbase outpoint index
  append_size(core, script.size());
  core.insert(core.end(), script.begin(), script.end());
  append_le(core, 0xffffffff, 4);       // input sequence
  append_size(core, witness ? 2 : 1);
  append_le(core, value, 8);            // reward, in satoshis
  append_size(core, payout_script.size());
  core.insert(core.end(), payout_script.begin(), payout_script.end());
  if (witness) {
    append_le(core, 0, 8);
    append_size(core, commitment.size());
    core.insert(core.end(), commitment.begin(), commitment.end());
  }

  plain.clear(); full.clear();
  append_le(plain, 2, 4);                // transaction version
  plain.insert(plain.end(), core.begin(), core.end());
  append_le(plain, 0, 4);                // locktime
  append_le(full, 2, 4);
  if (witness) { full.push_back(0); full.push_back(1); }
  full.insert(full.end(), core.begin(), core.end());
  if (witness) { full.push_back(1); full.push_back(32); full.insert(full.end(), 32, 0); }
  append_le(full, 0, 4);
  return true;
}

Bytes serialize_block(const BlockHeader& h, const Bytes& coinbase) {
  Bytes out;
  append_le(out, h.version, 4);
  out.insert(out.end(), h.hash_prev_block, h.hash_prev_block + 32);
  out.insert(out.end(), h.hash_merkle_root, h.hash_merkle_root + 32);
  append_le(out, h.time, 4);
  append_le(out, h.difficulty, 8);
  append_le(out, h.nonce, 4);
  append_le(out, h.shift, 2);
  append_size(out, h.adder.size());
  out.insert(out.end(), h.adder.begin(), h.adder.end());
  append_size(out, 1);
  out.insert(out.end(), coinbase.begin(), coinbase.end());
  return out;
}

bool proposal_check(const BlockHeader& header, const Bytes& coinbase) {
  const std::string data = encode_hex(serialize_block(header, coinbase));
  json_t* root = post("{\"jsonrpc\":\"1.0\",\"id\":\"GapMiner-Proposal\",\"method\":\"getblocktemplate\",\"params\":[{\"mode\":\"proposal\",\"data\":\"" + data + "\"}]}");
  if (!root) return false;
  json_t* result = json_object_get(root, "result");
  const bool accepted = result && json_is_null(result);
  if (!accepted) problem("block proposal rejected: " + std::string(json_is_string(result) ? json_string_value(result) : "invalid result"));
  json_decref(root);
  return accepted;
}
} // namespace

namespace GbtWorkBridge {
const std::string& last_submit_response() { return submit_response; }
bool enabled() {
  const char* value = std::getenv("GAPMINER_PRIVATE_GBT");
  return value && std::strcmp(value, "1") == 0;
}

void initialize(const std::string& userpass, const std::string& url, int timeout_seconds) {
  rpc_auth = userpass;
  rpc_url = url;
  rpc_timeout = timeout_seconds > 0 ? timeout_seconds : 5;
}

BlockHeader* request_work() {
  json_t* root = post("{\"jsonrpc\":\"1.0\",\"id\":\"GapMiner-GBT\",\"method\":\"getblocktemplate\",\"params\":[{\"rules\":[\"segwit\"]}]}");
  if (!root) return nullptr;
  json_t* result = json_object_get(root, "result");
  json_t* version = json_is_object(result) ? json_object_get(result, "version") : nullptr;
  json_t* previous = json_is_object(result) ? json_object_get(result, "previousblockhash") : nullptr;
  json_t* transactions = json_is_object(result) ? json_object_get(result, "transactions") : nullptr;
  json_t* curtime = json_is_object(result) ? json_object_get(result, "curtime") : nullptr;
  json_t* bits_text = json_is_object(result) ? json_object_get(result, "bits") : nullptr;
  json_t* height = json_is_object(result) ? json_object_get(result, "height") : nullptr;
  json_t* reward = json_is_object(result) ? json_object_get(result, "coinbasevalue") : nullptr;
  uint64_t bits = 0;
  Bytes previous_bytes, plain, full;
  bool valid = json_is_integer(version) && json_integer_value(version) >= 0 &&
               json_integer_value(version) <= std::numeric_limits<uint32_t>::max() &&
               json_is_string(previous) &&
               decode_hex(json_string_value(previous), previous_bytes) && previous_bytes.size() == 32 &&
               json_is_array(transactions) && json_array_size(transactions) == 0 &&
               json_is_integer(curtime) && json_integer_value(curtime) > 0 &&
               json_integer_value(curtime) <= std::numeric_limits<uint32_t>::max() &&
               json_is_string(bits_text) && parse_bits(json_string_value(bits_text), bits) &&
               json_is_integer(height) && json_integer_value(height) > 0 &&
               json_is_integer(reward) && json_integer_value(reward) >= 0;
  if (valid) valid = make_coinbase(result, uint64_t(json_integer_value(height)),
                                    uint64_t(json_integer_value(reward)), plain, full);
  if (!valid) { problem("template unsupported or malformed (nonempty transaction set is intentionally rejected)"); json_decref(root); return nullptr; }

  Bytes merkle = double_sha(plain);
  BlockHeader* block = new BlockHeader();
  block->version = uint32_t(json_integer_value(version));
  std::reverse(previous_bytes.begin(), previous_bytes.end());
  std::memcpy(block->hash_prev_block, previous_bytes.data(), 32);
  std::memcpy(block->hash_merkle_root, merkle.data(), 32);
  block->time = uint32_t(json_integer_value(curtime));
  block->difficulty = bits;
  block->target = bits;
  block->nonce = 0;
  block->shift = 1024;
  block->adder.assign(1, 0);
  json_decref(root);

  // The node checks consensus/coinbase/merkle without requiring PoW.
  static bool preflight_done = false;
  if (!preflight_done) {
    if (!proposal_check(*block, full)) { delete block; return nullptr; }
    preflight_done = true;
    problem("coinbase and full-block proposal accepted by private node; PoW not yet proven");
  }
  const std::string key(reinterpret_cast<const char*>(block->hash_merkle_root), 32);
  {
    std::lock_guard<std::mutex> guard(jobs_mutex);
    jobs[key] = {full};
    job_order.push_back(key);
    while (job_order.size() > 512) { jobs.erase(job_order.front()); job_order.pop_front(); }
  }
  return block;
}

bool submit_work(BlockHeader& header) {
  submit_response.clear();
  const std::string prev = encode_hex(
      Bytes(header.hash_prev_block, header.hash_prev_block + 32));
  const std::string key(reinterpret_cast<const char*>(header.hash_merkle_root), 32);
  Bytes coinbase;
  {
    std::lock_guard<std::mutex> guard(jobs_mutex);
    auto job = jobs.find(key);
    if (job == jobs.end()) {
      submit_response = "missing_private_coinbase";
      ResultJournal::instance().record_block(
          "node_rpc_diagnostic", &header, "rpc", -1,
          "prev=" + prev + ";reason=missing_private_coinbase");
      problem("solved header has no matching private coinbase; submission blocked");
      return false;
    }
    coinbase = job->second.coinbase;
  }
  const std::string block = encode_hex(serialize_block(header, coinbase));
  json_t* root = post("{\"jsonrpc\":\"1.0\",\"id\":\"GapMiner-Submit\",\"method\":\"submitblock\",\"params\":[\"" + block + "\"]}");
  if (!root) {
    submit_response = "no_rpc_result";
    ResultJournal::instance().record_block(
        "node_rpc_diagnostic", &header, "rpc", -1,
        "prev=" + prev + ";reason=no_rpc_result");
    return false;
  }
  json_t* result = json_object_get(root, "result");
  const bool accepted = result && json_is_null(result);
  const std::string reason = accepted ? "accepted" :
      (json_is_string(result) ? std::string(json_string_value(result))
                              : "invalid_result");
  submit_response = reason;
  ResultJournal::instance().record_block(
      "node_rpc_diagnostic", &header, "rpc", -1,
      "prev=" + prev + ";reason=" + reason.substr(0, 120));
  if (!accepted) problem("submitblock rejected: " + reason);
  json_decref(root);
  return accepted;
}
} // namespace GbtWorkBridge

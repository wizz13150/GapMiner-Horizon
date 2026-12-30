#include "../src/ConsoleDisplay.h"
#include "../src/InteractiveConsolePanel.h"

#include <cassert>
#include <iostream>
#include <sstream>
#include <string>

int main() {
  using gapminer::console::InteractivePanel;
  using gapminer::console::PanelPage;

  InteractivePanel panel;
  assert(!panel.active());
  assert(!panel.process_key('x'));
  assert(panel.process_key('i'));
  assert(panel.active());
  assert(panel.page() == PanelPage::kMain);
  assert(panel.process_key('I'));
  assert(!panel.active());
  assert(panel.process_key('i'));
  assert(panel.active());
  assert(panel.process_key(27));
  assert(!panel.active());
  assert(!panel.process_key(27));

  const std::string record =
      "{\"event\":\"node_accepted_pending_canonical\","
      "\"result_id\":\"abc\",\"timestamp_utc\":\"2026-08-03T10:00:00Z\","
      "\"shift\":512,\"gap_length\":1234,\"merit\":40.125000,"
      "\"gap_start_hex\":\"deadbeef\",\"gap_end_hex\":\"feedface\"}";
  assert(gapminer::console::json_text(record, "result_id") == "abc");
  assert(gapminer::console::json_number(record, "shift") == "512");
  assert(gapminer::console::json_number(record, "merit") == "40.125000");
  assert(gapminer::console::journal_status(
             "node_accepted_pending_canonical") ==
         "ACCEPTED/PENDING CANONICAL");
  assert(gapminer::console::journal_status("node_rejected_or_stale") ==
         "REJECTED");
  assert(gapminer::console::journal_status("queue_discarded_template_change") ==
         "STALE");
  assert(gapminer::console::journal_status("chain_orphan_detected") ==
         "ORPHAN");

  gapminer::console::PanelLiveView live;
  live.pool_mode = false;
  live.mode = "GPU-CRT";
  live.shift = "512";
  live.target = "21.038";
  live.search_merit = "40";
  live.elapsed = "00:00:42";
  live.prp_rate = "1 000 000";
  live.interval_rate = "5 000";
  live.legacy_pps = "100 000 000";
  live.pipeline = "stress pipeline";
  live.quality = "stress quality";
  live.pool_endpoint.clear();
  live.pool_connected = false;
  live.pool_authorized = false;
  live.pool_job_age_seconds = 0u;
  live.pool_share_target = "0.000";
  live.pool_pending_shares = 0u;
  live.submission.submitted = 1u;
  live.submission.accepted = 1u;
  live.submission.rejected = 0u;
  live.submission.stale = 0u;
  live.submission.network_blocks = 1u;
  live.errors = 0u;
  std::ostringstream rendered;
  std::streambuf *original = std::cout.rdbuf(rendered.rdbuf());
  assert(panel.process_key('I'));
  assert(panel.page() == PanelPage::kMain);
  panel.render(live, "missing-test-journal.jsonl");
  std::cout.rdbuf(original);
  assert(rendered.str().find("LIVE OBSERVATORY") != std::string::npos);
  assert(rendered.str().find("GPU-CRT") != std::string::npos);
  assert(rendered.str().find("PROFILE | SOLO") != std::string::npos);
  assert(rendered.str().find("INFORMATION MENU") != std::string::npos);
  assert(rendered.str().find("DURABLE PRIME-GAP RESULTS") ==
         std::string::npos);

  assert(panel.process_key('4'));
  assert(panel.page() == PanelPage::kResults);
  std::ostringstream results;
  original = std::cout.rdbuf(results.rdbuf());
  panel.render(live, "missing-test-journal.jsonl");
  std::cout.rdbuf(original);
  assert(results.str().find("FOUND PRIME GAPS") != std::string::npos);
  assert(panel.process_key('0'));
  assert(panel.page() == PanelPage::kMain);
  assert(panel.process_key(27));
  assert(!panel.active());

  live.pool_mode = true;
  live.pool_endpoint = "pool.example:1234";
  live.pool_connected = true;
  live.pool_authorized = true;
  live.pool_job_age_seconds = 7u;
  live.pool_share_target = "18.500";
  live.pool_pending_shares = 2u;
  gapminer::console::ShareHistoryEvent share;
  share.sequence = 1u;
  share.timestamp = 1785765600u;
  share.merit_micros = 18500000u;
  share.outcome = gapminer::console::ShareOutcome::kAccepted;
  live.share_history.push_back(share);
  assert(panel.process_key('I'));
  assert(panel.process_key('5'));
  std::ostringstream pool_status;
  original = std::cout.rdbuf(pool_status.rdbuf());
  panel.render(live, "missing-test-journal.jsonl");
  std::cout.rdbuf(original);
  assert(pool_status.str().find("PROFILE | POOL") != std::string::npos);
  assert(pool_status.str().find("pool.example:1234") != std::string::npos);
  assert(pool_status.str().find("Share M18.500") != std::string::npos);
  assert(pool_status.str().find("password") == std::string::npos);
  assert(panel.process_key('6'));
  std::ostringstream share_history;
  original = std::cout.rdbuf(share_history.rdbuf());
  panel.render(live, "missing-test-journal.jsonl");
  std::cout.rdbuf(original);
  assert(share_history.str().find("SHARE HISTORY") != std::string::npos);
  assert(share_history.str().find("ACCEPTED") != std::string::npos);
  assert(panel.process_key('I'));
  assert(!panel.active());

  std::cout << "console display and non-blocking key state test: PASS\n";
  return 0;
}

#ifndef GAPMINER_INTERACTIVE_CONSOLE_PANEL_H
#define GAPMINER_INTERACTIVE_CONSOLE_PANEL_H

#include "ConsoleDisplay.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <ctime>
#include <cstdint>
#include <deque>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <vector>

#ifdef WINDOWS
#include <conio.h>
#endif

namespace gapminer {
namespace console {

struct PanelLiveView {
  bool pool_mode;
  std::string mode;
  std::string shift;
  std::string target;
  std::string search_merit;
  std::string elapsed;
  std::string prp_rate;
  std::string interval_rate;
  std::string legacy_pps;
  std::string pipeline;
  std::string quality;
  std::string pool_endpoint;
  bool pool_connected;
  bool pool_authorized;
  std::uint64_t pool_job_age_seconds;
  std::string pool_share_target;
  std::uint64_t pool_pending_shares;
  SubmissionSnapshot submission;
  std::vector<ShareHistoryEvent> share_history;
  std::uint64_t errors;
};

struct JournalResult {
  std::string result_id;
  std::string timestamp;
  std::string event;
  std::string status;
  std::string merit;
  std::string gap_length;
  std::string shift;
  std::string start;
  std::string end;
};

inline std::string json_text(const std::string &line,
                             const std::string &name) {
  const std::string token = "\"" + name + "\":\"";
  const std::size_t begin = line.find(token);
  if (begin == std::string::npos)
    return std::string();
  const std::size_t value_begin = begin + token.size();
  const std::size_t value_end = line.find('"', value_begin);
  return value_end == std::string::npos
      ? std::string() : line.substr(value_begin, value_end - value_begin);
}

inline std::string json_number(const std::string &line,
                               const std::string &name) {
  const std::string token = "\"" + name + "\":";
  const std::size_t begin = line.find(token);
  if (begin == std::string::npos)
    return std::string();
  std::size_t value_begin = begin + token.size();
  while (value_begin < line.size() &&
         std::isspace(static_cast<unsigned char>(line[value_begin])))
    ++value_begin;
  std::size_t value_end = value_begin;
  while (value_end < line.size() &&
         (std::isdigit(static_cast<unsigned char>(line[value_end])) ||
          line[value_end] == '.' || line[value_end] == '-'))
    ++value_end;
  return line.substr(value_begin, value_end - value_begin);
}

inline std::string journal_status(const std::string &event) {
  if (event.find("orphan") != std::string::npos)
    return "ORPHAN";
  if (event.find("accepted") != std::string::npos)
    return "ACCEPTED/PENDING CANONICAL";
  if (event.find("rejected") != std::string::npos)
    return "REJECTED";
  if (event.find("stale") != std::string::npos ||
      event.find("discarded") != std::string::npos)
    return "STALE";
  if (event.find("submission") != std::string::npos)
    return "PENDING";
  if (event.find("validated") != std::string::npos)
    return "VALIDATED";
  return "FOUND";
}

inline Tone status_tone(const std::string &status) {
  if (status.find("ACCEPTED") != std::string::npos)
    return Tone::kSuccess;
  if (status == "REJECTED" || status == "STALE" || status == "ORPHAN")
    return Tone::kWarning;
  if (status == "PENDING")
    return Tone::kAccent;
  return Tone::kHighMerit;
}

inline std::deque<JournalResult> recent_journal_results(
    const std::string &path, std::size_t limit) {
  struct FileCloser {
    void operator()(FILE *file) const {
      if (file != NULL)
        std::fclose(file);
    }
  };
  std::deque<JournalResult> result;
  const std::size_t window = 1024u * 1024u;
  std::unique_ptr<FILE, FileCloser> input(std::fopen(path.c_str(), "rb"));
  if (!input)
    return result;

  bool positioned = false;
  std::size_t requested = 0u;
#ifdef WINDOWS
  if (_fseeki64(input.get(), 0, SEEK_END) == 0) {
    const __int64 size = _ftelli64(input.get());
    if (size >= 0) {
      const __int64 begin = size > static_cast<__int64>(window)
          ? size - static_cast<__int64>(window) : 0;
      requested = static_cast<std::size_t>(size - begin);
      positioned = _fseeki64(input.get(), begin, SEEK_SET) == 0;
    }
  }
#else
  if (fseeko(input.get(), 0, SEEK_END) == 0) {
    const off_t size = ftello(input.get());
    if (size >= 0) {
      const off_t begin = size > static_cast<off_t>(window)
          ? size - static_cast<off_t>(window) : 0;
      requested = static_cast<std::size_t>(size - begin);
      positioned = fseeko(input.get(), begin, SEEK_SET) == 0;
    }
  }
#endif
  if (!positioned)
    return result;

  std::vector<char> bytes(requested + 1u, '\0');
  const std::size_t count = requested == 0u ? 0u :
      std::fread(bytes.data(), 1u, requested, input.get());
  input.reset();
  const std::string snapshot(bytes.data(), count);
  std::size_t cursor = 0u;
  if (count == window) {
    const std::size_t first_newline = snapshot.find('\n');
    cursor = first_newline == std::string::npos
        ? snapshot.size() : first_newline + 1u;
  }

  std::map<std::string, JournalResult> by_id;
  std::deque<std::string> order;
  while (cursor < snapshot.size()) {
    const std::size_t newline = snapshot.find('\n', cursor);
    if (newline == std::string::npos)
      break;  // An append in progress is not a complete durable record yet.
    const std::string line = snapshot.substr(cursor, newline - cursor);
    cursor = newline + 1u;
    const std::string id = json_text(line, "result_id");
    if (id.empty())
      continue;
    JournalResult &item = by_id[id];
    if (item.result_id.empty()) {
      item.result_id = id;
    }
    order.erase(std::remove(order.begin(), order.end(), id), order.end());
    order.push_back(id);
    item.timestamp = json_text(line, "timestamp_utc");
    item.event = json_text(line, "event");
    item.status = journal_status(item.event);
    item.merit = json_number(line, "merit");
    item.gap_length = json_number(line, "gap_length");
    item.shift = json_number(line, "shift");
    item.start = json_text(line, "gap_start_hex");
    item.end = json_text(line, "gap_end_hex");
  }

  while (!order.empty() && result.size() < limit) {
    const std::string id = order.back();
    order.pop_back();
    result.push_back(by_id[id]);
  }
  return result;
}

enum class PanelPage {
  kClosed,
  kMain,
  kOverview,
  kPipeline,
  kSubmissions,
  kResults,
  kPoolStatus,
  kShareHistory
};

class InteractivePanel {
 public:
  InteractivePanel() : page_(PanelPage::kClosed) {}

  bool process_key(int key) {
    const PanelPage previous = page_;
    if (key == 'i' || key == 'I' || (key == 27 && active())) {
      page_ = active() ? PanelPage::kClosed : PanelPage::kMain;
    } else if (active()) {
      switch (key) {
        case '0': page_ = PanelPage::kMain; break;
        case '1': page_ = PanelPage::kOverview; break;
        case '2': page_ = PanelPage::kPipeline; break;
        case '3': page_ = PanelPage::kSubmissions; break;
        case '4': page_ = PanelPage::kResults; break;
        case '5': page_ = PanelPage::kPoolStatus; break;
        case '6': page_ = PanelPage::kShareHistory; break;
        default: break;
      }
    }
    return page_ != previous;
  }

  bool poll() {
#ifdef WINDOWS
    bool changed = false;
    bool command_consumed = false;
    while (_kbhit()) {
      const int key = _getch();
      if (key == 0 || key == 224) {
        if (_kbhit())
          (void)_getch();
        continue;
      }
      if (!command_consumed && is_command(key)) {
        changed = process_key(key);
        command_consumed = true;
      }
    }
    return changed;
#else
    return false;
#endif
  }

  bool active() const { return page_ != PanelPage::kClosed; }
  PanelPage page() const { return page_; }

  /* Caller owns the process-wide console output lock. */
  void clear_display() const { clear(); }

  void render(const PanelLiveView &live, const std::string &journal_path) const {
    clear();
    write_title("LIVE OBSERVATORY | READ-ONLY | [I]/[Esc] close");
    std::cout << "PROFILE | " << (live.pool_mode ? "POOL" : "SOLO")
              << " | " << live.mode << " | shift " << live.shift
              << " | target M" << live.target
              << " | search M" << live.search_merit
              << " | run " << live.elapsed << std::endl;
    std::cout << std::endl;

    switch (page_) {
      case PanelPage::kMain:
        render_main();
        break;
      case PanelPage::kOverview:
        render_overview(live);
        break;
      case PanelPage::kPipeline:
        render_pipeline(live);
        break;
      case PanelPage::kSubmissions:
        render_submissions(live);
        break;
      case PanelPage::kResults:
        render_results(journal_path);
        break;
      case PanelPage::kPoolStatus:
        render_pool_status(live);
        break;
      case PanelPage::kShareHistory:
        render_share_history(live);
        break;
      case PanelPage::kClosed:
        return;
    }

    std::cout << std::endl;
    set_tone(Tone::kMuted);
    std::cout << "CONTROL | Observation only; input never changes or pauses "
                 "mining. [0] main menu."
              << std::endl;
    reset_tone();
  }

 private:
  static bool is_command(int key) {
    return key == 'i' || key == 'I' || key == 27 ||
           (key >= '0' && key <= '6');
  }

  static void render_main() {
    set_tone(Tone::kAccent);
    std::cout << "INFORMATION MENU" << std::endl;
    reset_tone();
    std::cout << "  [1] Mining overview and real throughput" << std::endl;
    std::cout << "  [2] Pipeline and search-quality telemetry" << std::endl;
    std::cout << "  [3] Submission outcomes" << std::endl;
    std::cout << "  [4] Found prime gaps and durable results" << std::endl;
    std::cout << "  [5] Pool / Stratum status" << std::endl;
    std::cout << "  [6] Share history" << std::endl;
    std::cout << std::endl
              << "Select 1-6. Press I or Esc to return to mining display."
              << std::endl;
  }

  static void render_overview(const PanelLiveView &live) {
    set_tone(Tone::kAccent);
    std::cout << "[1] MINING OVERVIEW" << std::endl;
    reset_tone();
    std::cout << "   REAL | PRP " << live.prp_rate
              << "/s | Intervals " << live.interval_rate << "/s"
              << std::endl;
    std::cout << "  MODEL | Legacy " << live.legacy_pps << " PPS" << std::endl;
    std::cout << "QUALITY | " << live.quality << std::endl;
  }

  static void render_pipeline(const PanelLiveView &live) {
    set_tone(Tone::kAccent);
    std::cout << "[2] PIPELINE AND SEARCH QUALITY" << std::endl;
    reset_tone();
    std::cout << "PIPELINE | " << live.pipeline << std::endl;
    std::cout << " QUALITY | " << live.quality << std::endl;
    std::cout << "   RATES | PRP " << live.prp_rate
              << "/s | Intervals " << live.interval_rate << "/s"
              << std::endl;
  }

  static void render_submissions(const PanelLiveView &live) {
    set_tone(Tone::kAccent);
    std::cout << "[3] SUBMISSION OUTCOMES" << std::endl;
    reset_tone();
    std::cout << (live.pool_mode ? "Pool shares" : "Solo submissions")
              << " | Submitted " << live.submission.submitted
              << " | Accepted ";
    set_tone(Tone::kSuccess);
    std::cout << live.submission.accepted;
    reset_tone();
    std::cout << " | Rejected ";
    if (live.submission.rejected != 0u)
      set_tone(Tone::kWarning);
    std::cout << live.submission.rejected;
    reset_tone();
    std::cout << " | Stale ";
    if (live.submission.stale != 0u)
      set_tone(Tone::kWarning);
    std::cout << live.submission.stale;
    reset_tone();
    std::cout << " | Errors ";
    if (live.errors != 0u)
      set_tone(Tone::kError);
    std::cout << live.errors << std::endl;
    reset_tone();
    std::cout << "NETWORK | Accepted blocks "
              << live.submission.network_blocks << std::endl;
  }

  static void render_results(const std::string &journal_path) {
    set_tone(Tone::kAccent);
    std::cout << "[4] FOUND PRIME GAPS (durable journal, newest first)"
              << std::endl;
    reset_tone();
    const std::deque<JournalResult> recent =
        recent_journal_results(journal_path, 4u);
    if (recent.empty()) {
      set_tone(Tone::kMuted);
      std::cout << "  No durable result has been recorded in this journal."
                << std::endl;
      reset_tone();
    }
    for (std::deque<JournalResult>::const_iterator item = recent.begin();
         item != recent.end(); ++item) {
      set_tone(status_tone(item->status));
      std::cout << "  " << item->timestamp << " | M" << item->merit
                << " | gap " << item->gap_length << " | shift " << item->shift
                << " | " << item->status << std::endl;
      reset_tone();
      std::cout << "    start 0x" << item->start << std::endl;
      std::cout << "    end   0x" << item->end << std::endl;
    }
    std::cout << std::endl << "JOURNAL | " << journal_path << std::endl;
  }

  static const char *yes_no(bool value) { return value ? "YES" : "NO"; }

  static void render_pool_status(const PanelLiveView &live) {
    set_tone(Tone::kAccent);
    std::cout << "[5] POOL / STRATUM STATUS" << std::endl;
    reset_tone();
    if (!live.pool_mode) {
      set_tone(Tone::kMuted);
      std::cout << "  Not active: this mining session uses SOLO RPC."
                << std::endl;
      reset_tone();
      return;
    }
    std::cout << " SERVER | " << live.pool_endpoint << std::endl;
    std::cout << "SESSION | Connected " << yes_no(live.pool_connected)
              << " | Authorized " << yes_no(live.pool_authorized)
              << " | Job age " << live.pool_job_age_seconds << "s"
              << std::endl;
    std::cout << " TARGET | Share M" << live.pool_share_target
              << " | Network M" << live.target << std::endl;
    std::cout << " SHARES | Pending " << live.pool_pending_shares
              << " | Submitted " << live.submission.submitted
              << " | Accepted " << live.submission.accepted
              << " | Rejected " << live.submission.rejected
              << " | Stale " << live.submission.stale << std::endl;
    std::cout << " BLOCKS | Network accepted "
              << live.submission.network_blocks << std::endl;
  }

  static const char *outcome_text(ShareOutcome outcome) {
    switch (outcome) {
      case ShareOutcome::kSubmitted: return "SUBMITTED";
      case ShareOutcome::kAccepted: return "ACCEPTED";
      case ShareOutcome::kRejected: return "REJECTED";
      case ShareOutcome::kStale: return "STALE";
    }
    return "UNKNOWN";
  }

  static Tone outcome_tone(ShareOutcome outcome) {
    if (outcome == ShareOutcome::kAccepted)
      return Tone::kSuccess;
    if (outcome == ShareOutcome::kRejected || outcome == ShareOutcome::kStale)
      return Tone::kWarning;
    return Tone::kAccent;
  }

  static std::string history_time(std::uint64_t timestamp) {
    const std::time_t raw = static_cast<std::time_t>(timestamp);
    std::tm value;
#ifdef WINDOWS
    if (localtime_s(&value, &raw) != 0)
      return "--:--:--";
#else
    if (localtime_r(&raw, &value) == NULL)
      return "--:--:--";
#endif
    char text[16];
    return std::strftime(text, sizeof(text), "%H:%M:%S", &value) == 0u
        ? std::string("--:--:--") : std::string(text);
  }

  static void render_share_history(const PanelLiveView &live) {
    set_tone(Tone::kAccent);
    std::cout << "[6] SHARE HISTORY (newest first)" << std::endl;
    reset_tone();
    if (!live.pool_mode) {
      set_tone(Tone::kMuted);
      std::cout << "  Pool share history is unavailable in SOLO RPC mode."
                << std::endl;
      reset_tone();
      return;
    }
    if (live.share_history.empty()) {
      set_tone(Tone::kMuted);
      std::cout << "  No pool share event recorded in this session."
                << std::endl;
      reset_tone();
      return;
    }
    for (std::vector<ShareHistoryEvent>::const_iterator event =
             live.share_history.begin(); event != live.share_history.end();
         ++event) {
      set_tone(outcome_tone(event->outcome));
      std::cout << "  " << history_time(event->timestamp) << " | M"
                << (event->merit_micros / 1000000u) << '.'
                << std::setfill('0') << std::setw(6)
                << (event->merit_micros % 1000000u) << std::setfill(' ')
                << " | " << outcome_text(event->outcome) << std::endl;
      reset_tone();
    }
  }

  static void clear() {
#ifdef WINDOWS
    const HANDLE output = GetStdHandle(STD_OUTPUT_HANDLE);
    CONSOLE_SCREEN_BUFFER_INFO info;
    if (output == INVALID_HANDLE_VALUE || output == NULL ||
        GetConsoleScreenBufferInfo(output, &info) == 0)
      return;
    const DWORD cells = static_cast<DWORD>(info.dwSize.X) *
                        static_cast<DWORD>(info.dwSize.Y);
    DWORD written = 0u;
    const COORD origin = {0, 0};
    FillConsoleOutputCharacterA(output, ' ', cells, origin, &written);
    FillConsoleOutputAttribute(output, default_attributes(), cells, origin,
                               &written);
    SetConsoleCursorPosition(output, origin);
#endif
  }

  PanelPage page_;
};

}  // namespace console
}  // namespace gapminer

#endif

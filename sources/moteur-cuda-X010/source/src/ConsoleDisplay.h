#ifndef GAPMINER_CONSOLE_DISPLAY_H
#define GAPMINER_CONSOLE_DISPLAY_H

#include <atomic>
#include <algorithm>
#include <ctime>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

#ifdef WINDOWS
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace gapminer {
namespace console {

enum class Tone {
  kDefault,
  kAccent,
  kSuccess,
  kWarning,
  kError,
  kHighMerit,
  kMuted
};

inline bool is_console_output() {
#ifdef WINDOWS
  const HANDLE output = GetStdHandle(STD_OUTPUT_HANDLE);
  DWORD mode = 0u;
  return output != INVALID_HANDLE_VALUE && output != NULL &&
         GetConsoleMode(output, &mode) != 0;
#else
  return false;
#endif
}

#ifdef WINDOWS
inline WORD default_attributes() {
  static const WORD attributes = []() -> WORD {
    CONSOLE_SCREEN_BUFFER_INFO info;
    const HANDLE output = GetStdHandle(STD_OUTPUT_HANDLE);
    if (output != INVALID_HANDLE_VALUE && output != NULL &&
        GetConsoleScreenBufferInfo(output, &info) != 0)
      return info.wAttributes;
    return FOREGROUND_RED | FOREGROUND_GREEN | FOREGROUND_BLUE;
  }();
  return attributes;
}
#endif

inline void set_tone(Tone tone) {
#ifdef WINDOWS
  if (!is_console_output())
    return;
  std::cout.flush();
  WORD attributes = default_attributes();
  switch (tone) {
    case Tone::kAccent:
      attributes = FOREGROUND_GREEN | FOREGROUND_BLUE |
                   FOREGROUND_INTENSITY;
      break;
    case Tone::kSuccess:
      attributes = FOREGROUND_GREEN | FOREGROUND_INTENSITY;
      break;
    case Tone::kWarning:
      attributes = FOREGROUND_RED | FOREGROUND_GREEN |
                   FOREGROUND_INTENSITY;
      break;
    case Tone::kError:
      attributes = FOREGROUND_RED | FOREGROUND_INTENSITY;
      break;
    case Tone::kHighMerit:
      attributes = FOREGROUND_RED | FOREGROUND_BLUE |
                   FOREGROUND_INTENSITY;
      break;
    case Tone::kMuted:
      attributes = FOREGROUND_RED | FOREGROUND_GREEN | FOREGROUND_BLUE;
      break;
    case Tone::kDefault:
      break;
  }
  SetConsoleTextAttribute(GetStdHandle(STD_OUTPUT_HANDLE), attributes);
#else
  (void)tone;
#endif
}

inline void reset_tone() { set_tone(Tone::kDefault); }

inline unsigned console_width() {
#ifdef WINDOWS
  CONSOLE_SCREEN_BUFFER_INFO info;
  const HANDLE output = GetStdHandle(STD_OUTPUT_HANDLE);
  if (output != INVALID_HANDLE_VALUE && output != NULL &&
      GetConsoleScreenBufferInfo(output, &info) != 0) {
    const unsigned width = static_cast<unsigned>(
        info.srWindow.Right - info.srWindow.Left + 1);
    return (std::max)(72u, (std::min)(width, 180u));
  }
#endif
  return 100u;
}

inline void write_title(const std::string &label) {
  const unsigned width = console_width();
  std::string title = "== GAPCOIN PRIME-GAP SEARCH :: " + label + " ";
  if (title.size() < width)
    title.append(width - title.size(), '=');
  else if (title.size() > width)
    title.resize(width);
  set_tone(Tone::kAccent);
  std::cout << title << std::endl;
  reset_tone();
}

struct SubmissionSnapshot {
  std::uint64_t submitted;
  std::uint64_t accepted;
  std::uint64_t rejected;
  std::uint64_t stale;
  std::uint64_t network_blocks;
};

enum class ShareOutcome : std::uint64_t {
  kSubmitted = 1u,
  kAccepted = 2u,
  kRejected = 3u,
  kStale = 4u
};

struct ShareHistoryEvent {
  std::uint64_t sequence;
  std::uint64_t timestamp;
  std::uint64_t merit_micros;
  ShareOutcome outcome;
};

struct ShareHistorySlot {
  ShareHistorySlot()
      : published(0u), timestamp(0u), merit_micros(0u), outcome(0u) {}
  std::atomic<std::uint64_t> published;
  std::atomic<std::uint64_t> timestamp;
  std::atomic<std::uint64_t> merit_micros;
  std::atomic<std::uint64_t> outcome;
};

inline std::atomic<std::uint64_t> &submitted_counter() {
  static std::atomic<std::uint64_t> value(0u);
  return value;
}

inline std::atomic<std::uint64_t> &accepted_counter() {
  static std::atomic<std::uint64_t> value(0u);
  return value;
}

inline std::atomic<std::uint64_t> &rejected_counter() {
  static std::atomic<std::uint64_t> value(0u);
  return value;
}

inline std::atomic<std::uint64_t> &stale_counter() {
  static std::atomic<std::uint64_t> value(0u);
  return value;
}

inline std::atomic<std::uint64_t> &network_blocks_counter() {
  static std::atomic<std::uint64_t> value(0u);
  return value;
}

inline std::atomic<std::uint64_t> &share_history_sequence() {
  static std::atomic<std::uint64_t> value(0u);
  return value;
}

inline ShareHistorySlot *share_history_slots() {
  static ShareHistorySlot slots[8];
  return slots;
}

inline void record_share_history(ShareOutcome outcome, double merit) {
  const std::uint64_t sequence =
      share_history_sequence().fetch_add(1u, std::memory_order_relaxed) + 1u;
  ShareHistorySlot &slot = share_history_slots()[(sequence - 1u) % 8u];
  slot.published.store(0u, std::memory_order_release);
  slot.timestamp.store(static_cast<std::uint64_t>(std::time(NULL)),
                       std::memory_order_relaxed);
  const double positive_merit = merit > 0.0 ? merit : 0.0;
  slot.merit_micros.store(
      static_cast<std::uint64_t>(positive_merit * 1000000.0),
      std::memory_order_relaxed);
  slot.outcome.store(static_cast<std::uint64_t>(outcome),
                     std::memory_order_relaxed);
  slot.published.store(sequence, std::memory_order_release);
}

inline std::vector<ShareHistoryEvent> share_history_snapshot() {
  std::vector<ShareHistoryEvent> result;
  const std::uint64_t newest =
      share_history_sequence().load(std::memory_order_acquire);
  const std::uint64_t oldest = newest > 8u ? newest - 7u : 1u;
  if (newest == 0u)
    return result;
  for (std::uint64_t sequence = newest;; --sequence) {
    const ShareHistorySlot &slot =
        share_history_slots()[(sequence - 1u) % 8u];
    if (slot.published.load(std::memory_order_acquire) == sequence) {
      ShareHistoryEvent event;
      event.sequence = sequence;
      event.timestamp = slot.timestamp.load(std::memory_order_relaxed);
      event.merit_micros = slot.merit_micros.load(std::memory_order_relaxed);
      event.outcome = static_cast<ShareOutcome>(
          slot.outcome.load(std::memory_order_relaxed));
      if (slot.published.load(std::memory_order_acquire) == sequence)
        result.push_back(event);
    }
    if (sequence == oldest)
      break;
  }
  return result;
}

inline void record_submitted() {
  submitted_counter().fetch_add(1u, std::memory_order_relaxed);
}

inline void record_accepted() {
  accepted_counter().fetch_add(1u, std::memory_order_relaxed);
}

inline void record_rejected() {
  rejected_counter().fetch_add(1u, std::memory_order_relaxed);
}

inline void record_stale() {
  stale_counter().fetch_add(1u, std::memory_order_relaxed);
}

inline void record_network_block() {
  network_blocks_counter().fetch_add(1u, std::memory_order_relaxed);
}

inline SubmissionSnapshot submission_snapshot() {
  SubmissionSnapshot snapshot;
  snapshot.submitted = submitted_counter().load(std::memory_order_relaxed);
  snapshot.accepted = accepted_counter().load(std::memory_order_relaxed);
  snapshot.rejected = rejected_counter().load(std::memory_order_relaxed);
  snapshot.stale = stale_counter().load(std::memory_order_relaxed);
  snapshot.network_blocks =
      network_blocks_counter().load(std::memory_order_relaxed);
  return snapshot;
}

}  // namespace console
}  // namespace gapminer

#endif

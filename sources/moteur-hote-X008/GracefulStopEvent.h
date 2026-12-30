// GPL-3.0-or-later, like the GapMiner host. Isolated X008 lifecycle adapter.
// No mining logic, GPU work, polling thread, clock or power setting is changed.
#pragma once
#include <cstdlib>
#include <cstring>
#ifdef WINDOWS
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

class GracefulStopEvent {
public:
  GracefulStopEvent() = default;
  GracefulStopEvent(const GracefulStopEvent&) = delete;
  GracefulStopEvent& operator=(const GracefulStopEvent&) = delete;
  ~GracefulStopEvent() {
#ifdef WINDOWS
    if (event_) CloseHandle(event_);
#endif
  }
  bool initialize(const char* name) {
    if (!name || !*name) return true; // Default remains disabled.
#ifdef WINDOWS
    static const char prefix[] = "Local\\GapMiner.X008.";
    if (event_ || std::strncmp(name, prefix, sizeof(prefix)-1) != 0 ||
        std::strlen(name) != sizeof(prefix)-1+36) return false;
    for (unsigned i=0; i<36; ++i) {
      const char c=name[sizeof(prefix)-1+i];
      if (i==8 || i==13 || i==18 || i==23) { if (c!='-') return false; }
      else if (!((c>='0'&&c<='9')||(c>='a'&&c<='f')||(c>='A'&&c<='F'))) return false;
    }
    SetLastError(ERROR_SUCCESS);
    event_=CreateEventA(nullptr, TRUE, FALSE, name);
    const DWORD error=GetLastError();
    if (!event_ || error==ERROR_ALREADY_EXISTS) {
      if (event_) CloseHandle(event_);
      event_=nullptr;
      return false; // Never bind a stale or pre-signaled request.
    }
    return true;
#else
    return false;
#endif
  }
  bool requested() const {
#ifdef WINDOWS
    if (!event_) return false;
    const DWORD status=WaitForSingleObject(event_,0);
    // A failed control handle also requests orderly shutdown, not false work.
    return status!=WAIT_TIMEOUT;
#else
    return false;
#endif
  }
private:
#ifdef WINDOWS
  HANDLE event_=nullptr;
#endif
};

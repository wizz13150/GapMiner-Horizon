#pragma once
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <cstdio>
// Host-only per-worker control; no filesystem polling, CUDA synchronization,
// or arithmetic on the CPU. PID-scoped mapping dies when all handles close.
struct alignas(8) AstraG1Control {
  volatile LONG mode;
  volatile LONG fault;
  volatile LONG64 shadow_tests;
  volatile LONG64 candidate_calls;
  volatile LONG64 reference_calls;
};
inline AstraG1Control* astra_g1_control(int initial_mode) {
  struct Mapping {
    HANDLE handle=nullptr; AstraG1Control* view=nullptr;
    explicit Mapping(int initial) {
      wchar_t name[96];
      swprintf_s(name,L"Local\\GapMiner.AstraG1.%lu",GetCurrentProcessId());
      handle=CreateFileMappingW(INVALID_HANDLE_VALUE,nullptr,PAGE_READWRITE,0,
          sizeof(AstraG1Control),name);
      if(!handle)return;
      bool created=GetLastError()!=ERROR_ALREADY_EXISTS;
      view=static_cast<AstraG1Control*>(MapViewOfFile(handle,FILE_MAP_ALL_ACCESS,0,0,sizeof(AstraG1Control)));
      if(view && created) InterlockedExchange(&view->mode,initial);
    }
    ~Mapping(){if(view)UnmapViewOfFile(view);if(handle)CloseHandle(handle);}
  };
  static Mapping mapping(initial_mode);
  return mapping.view;
}
#endif

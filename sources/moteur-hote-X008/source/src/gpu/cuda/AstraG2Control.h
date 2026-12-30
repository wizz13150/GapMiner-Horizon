#pragma once
#if defined(_WIN32)
#include "AstraG1Control.h"
struct alignas(8) AstraG2Control {
  volatile LONG mode, fault;
  volatile LONG64 shadow_tests, candidate_calls, reference_calls, shadow_prp;
  volatile LONG cooldown_ms, reserved;
  volatile LONG64 thermal_gate_wall_ms;
  volatile LONG64 sieve_shadow_rows;
};
inline AstraG2Control* astra_g2_control() {
  struct Mapping {
    HANDLE handle=nullptr; AstraG2Control* view=nullptr;
    Mapping() {
      wchar_t name[96];
      swprintf_s(name,L"Local\\GapMiner.AstraG4T.%lu",GetCurrentProcessId());
      handle=CreateFileMappingW(INVALID_HANDLE_VALUE,nullptr,PAGE_READWRITE,0,sizeof(AstraG2Control),name);
      if(handle)view=static_cast<AstraG2Control*>(MapViewOfFile(handle,FILE_MAP_ALL_ACCESS,0,0,sizeof(AstraG2Control)));
    }
    ~Mapping(){if(view)UnmapViewOfFile(view);if(handle)CloseHandle(handle);}
  };
  static Mapping mapping;
  return mapping.view;
}
#else
struct AstraG2Control {};
inline AstraG2Control* astra_g2_control(){return nullptr;}
#endif

/**
 *  some memory related functions
 */
#ifndef __MEMORY__
#define __MEMORY__

#include "memory.h"
#include <stdio.h>
#ifdef _WIN32
#include <windows.h>
#else
#include <unistd.h>
#endif

/**
 * Returns the Total Memory of the underlying System
 */
uint64_t get_total_memory_size() {
#ifdef _WIN32
  MEMORYSTATUSEX status;
  status.dwLength = sizeof(status);
  if (!GlobalMemoryStatusEx(&status))
    return 0;
  return (uint64_t) status.ullTotalPhys;
#else
  uint64_t pages = sysconf(_SC_PHYS_PAGES);
  uint64_t page_size = sysconf(_SC_PAGE_SIZE);
  return pages * page_size;
#endif
}

/**
 * returns the human readable Bytes as a String 
 */
char* readable_fs(long double size, char *buf) {

  int i = 0;
  const char* units[] = {"B", "kB", "MB", "GB", "TB", "PB", "EB", "ZB", "YB"};

  while (size >= 1000.0) {
      size /= 1024.0;
      i++;
  }

  sprintf(buf, "%5Lf %s", size, units[i]);
  return buf;
}


#endif /* __MEMORY__ */

#pragma once

#include <windows.h>

#include <cstring>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace frontier_pari {

class exact_runtime {
 public:
  explicit exact_runtime(const std::filesystem::path &library_path) {
    if (!std::filesystem::is_regular_file(library_path))
      throw std::runtime_error("PARI library is missing");
    std::vector<wchar_t> old_directory(32768, L'\0');
    const DWORD old_length = GetDllDirectoryW(
        static_cast<DWORD>(old_directory.size()), old_directory.data());
    if (!SetDllDirectoryW(library_path.parent_path().c_str()))
      throw std::runtime_error("cannot bind PARI dependency directory");
    module_ = LoadLibraryW(library_path.c_str());
    if (old_length != 0 && old_length < old_directory.size())
      SetDllDirectoryW(old_directory.data());
    else
      SetDllDirectoryW(nullptr);
    if (module_ == nullptr) throw std::runtime_error("cannot load PARI library");
    pari_init_ = load<pari_init_fn>("pari_init");
    pari_close_ = load<pari_close_fn>("pari_close");
    gp_read_str_ = load<gp_read_str_fn>("gp_read_str");
    gen_to_str_ = load<gen_to_str_fn>("GENtostr");
    pari_free_ = load<pari_free_fn>("pari_free");
    get_avma_ = load<get_avma_fn>("get_avma");
    set_avma_ = load<set_avma_fn>("set_avma");
    pari_thread_alloc_ = load<pari_thread_alloc_fn>("pari_thread_alloc");
    pari_thread_start_ = load<pari_thread_start_fn>("pari_thread_start");
    pari_thread_close_ = load<pari_thread_close_fn>("pari_thread_close");
    pari_thread_free_ = load<pari_thread_free_fn>("pari_thread_free");
    pari_init_(512ULL * 1024ULL * 1024ULL, 1000000UL);
    initialized_ = true;
  }

  exact_runtime(const exact_runtime &) = delete;
  exact_runtime &operator=(const exact_runtime &) = delete;

  ~exact_runtime() {
    if (initialized_) pari_close_();
    if (module_ != nullptr) FreeLibrary(module_);
  }

  std::string evaluate(const std::string &expression) {
    const uintptr_t saved = get_avma_();
    void *value = gp_read_str_(expression.c_str());
    if (value == nullptr) {
      set_avma_(saved);
      throw std::runtime_error("PARI evaluation returned null");
    }
    char *encoded = gen_to_str_(value);
    if (encoded == nullptr) {
      set_avma_(saved);
      throw std::runtime_error("PARI serialization returned null");
    }
    std::string result(encoded);
    pari_free_(encoded);
    set_avma_(saved);
    return result;
  }

  // PARI requires a stack/TLS context created on the initialized main thread
  // before any worker thread enters libpari. The structure is intentionally
  // opaque here: the pinned PARI ABI currently occupies 136 bytes, while this
  // caller-owned, aligned storage reserves 512 bytes and never inspects it.
  static constexpr size_t thread_storage_bytes = 512;

  void thread_allocate(void *storage, size_t bytes,
                       size_t stack_bytes = 512ULL * 1024ULL * 1024ULL) {
    if (storage == nullptr || bytes < thread_storage_bytes)
      throw std::runtime_error("PARI thread storage is too small");
    std::memset(storage, 0, bytes);
    pari_thread_alloc_(storage, stack_bytes, nullptr);
  }

  void thread_start(void *storage) {
    if (storage == nullptr)
      throw std::runtime_error("PARI thread storage is null");
    (void)pari_thread_start_(storage);
  }

  void thread_close() { pari_thread_close_(); }

  void thread_free(void *storage) {
    if (storage != nullptr) pari_thread_free_(storage);
  }

  static std::vector<uint64_t> unsigned_integers(const std::string &text) {
    std::vector<uint64_t> result;
    for (size_t cursor = 0; cursor < text.size();) {
      if (text[cursor] < '0' || text[cursor] > '9') {
        ++cursor;
        continue;
      }
      uint64_t value = 0;
      do {
        const uint32_t digit = static_cast<uint32_t>(text[cursor] - '0');
        if (value > (UINT64_MAX - digit) / 10ULL)
          throw std::runtime_error("PARI integer response overflow");
        value = value * 10ULL + digit;
        ++cursor;
      } while (cursor < text.size() && text[cursor] >= '0' &&
               text[cursor] <= '9');
      result.push_back(value);
    }
    return result;
  }

 private:
  using pari_init_fn = void(__cdecl *)(size_t, unsigned long);
  using pari_close_fn = void(__cdecl *)();
  using gp_read_str_fn = void *(__cdecl *)(const char *);
  using gen_to_str_fn = char *(__cdecl *)(void *);
  using pari_free_fn = void(__cdecl *)(void *);
  using get_avma_fn = uintptr_t(__cdecl *)();
  using set_avma_fn = void(__cdecl *)(uintptr_t);
  using pari_thread_alloc_fn = void(__cdecl *)(void *, size_t, void *);
  using pari_thread_start_fn = void *(__cdecl *)(void *);
  using pari_thread_close_fn = void(__cdecl *)();
  using pari_thread_free_fn = void(__cdecl *)(void *);

  template <class Function>
  Function load(const char *name) {
    FARPROC address = GetProcAddress(module_, name);
    if (address == nullptr)
      throw std::runtime_error(std::string("missing PARI export: ") + name);
    return reinterpret_cast<Function>(address);
  }

  HMODULE module_ = nullptr;
  pari_init_fn pari_init_ = nullptr;
  pari_close_fn pari_close_ = nullptr;
  gp_read_str_fn gp_read_str_ = nullptr;
  gen_to_str_fn gen_to_str_ = nullptr;
  pari_free_fn pari_free_ = nullptr;
  get_avma_fn get_avma_ = nullptr;
  set_avma_fn set_avma_ = nullptr;
  pari_thread_alloc_fn pari_thread_alloc_ = nullptr;
  pari_thread_start_fn pari_thread_start_ = nullptr;
  pari_thread_close_fn pari_thread_close_ = nullptr;
  pari_thread_free_fn pari_thread_free_ = nullptr;
  bool initialized_ = false;
};

}  // namespace frontier_pari

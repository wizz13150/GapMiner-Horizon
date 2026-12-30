/*
 * GapMiner optional CUDA backend ABI v1.
 *
 * Windows x64 C ABI shared by the MinGW miner and an nvcc/MSVC CUDA DLL.
 * It deliberately contains no C++ library, exception, bool, size_t, GMP,
 * CUDA runtime type, nonce, adder, endpoint, or consensus result.
 */
#ifndef GAPMINER_CUDA_PLUGIN_ABI_V1_H
#define GAPMINER_CUDA_PLUGIN_ABI_V1_H

#include <stdint.h>

#if defined(_WIN32)
#  define GM_CUDA_CALL __cdecl
#  define GM_CUDA_EXPORT __declspec(dllexport)
#else
#  define GM_CUDA_CALL
#  define GM_CUDA_EXPORT
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define GM_CUDA_ABI_V1 UINT32_C(0x00010000)

#define GM_CUDA_CAP_DISCOVERY       UINT64_C(0x0000000000000001)
#define GM_CUDA_CAP_ROUND_ENVELOPE  UINT64_C(0x0000000000000002)
#define GM_CUDA_CAP_GPU_CRT         UINT64_C(0x0000000000000004)

enum gm_cuda_status_v1 {
  GM_CUDA_OK = 0,
  GM_CUDA_E_INVALID_ARGUMENT = 1,
  GM_CUDA_E_UNSUPPORTED = 2,
  GM_CUDA_E_BUSY = 3,
  GM_CUDA_E_STALE_GENERATION = 4,
  GM_CUDA_E_NO_EVENT = 5,
  GM_CUDA_E_BUFFER_TOO_SMALL = 6,
  GM_CUDA_E_PROTOCOL = 7,
  GM_CUDA_E_INTERNAL = 8
};

enum gm_cuda_mode_v1 {
  GM_CUDA_MODE_GPU = 1,
  GM_CUDA_MODE_GPU_CRT = 2
};

enum gm_cuda_event_kind_v1 {
  GM_CUDA_EVENT_NONE = 0,
  /*
   * A versioned opaque observation is never a share, a prime, or a hit.
   * Only reviewed host code may interpret a future format_id payload.
   */
  GM_CUDA_EVENT_ROUND_OBSERVATION = 1,
  GM_CUDA_EVENT_ROUND_COMPLETE = 2
};

enum gm_cuda_round_status_v1 {
  GM_CUDA_ROUND_STATUS_UNSPECIFIED = 0,
  GM_CUDA_ROUND_STATUS_PROGRESS = 1,
  GM_CUDA_ROUND_STATUS_COMPLETE = 2,
  GM_CUDA_ROUND_STATUS_CANCELLED = 3,
  GM_CUDA_ROUND_STATUS_REJECTED = 4,
  GM_CUDA_ROUND_STATUS_BACKEND_ERROR = 5
};

typedef void *gm_cuda_context_handle_v1;
typedef uint64_t gm_cuda_event_handle_v1;

struct gm_cuda_plugin_info_v1 {
  uint32_t struct_size;
  uint32_t api_version;
  uint64_t capabilities;
  uint32_t abi_word_order; /* 1: little-endian uint32 words on the wire. */
  uint32_t reserved0;
  char plugin_name[64];
  char plugin_build[64];
  uint64_t reserved[4];
};

struct gm_cuda_device_info_v1 {
  uint32_t struct_size;
  uint32_t api_version;
  uint32_t device_index;
  uint32_t cuda_ordinal;
  uint32_t compute_major;
  uint32_t compute_minor;
  uint64_t capabilities;
  char device_name[96];
  char device_uuid[40];
  uint64_t reserved[4];
};

struct gm_cuda_context_create_v1 {
  uint32_t struct_size;
  uint32_t api_version;
  uint32_t device_index;
  uint32_t requested_mode;
  uint64_t required_capabilities;
  uint64_t reserved[6];
};

/*
 * Every submitted round begins with this POD envelope, followed immediately
 * by payload_bytes opaque bytes. format_id selects a separately reviewed wire
 * schema. ABI v1 intentionally defines no mathematical job payload.
 */
struct gm_cuda_round_envelope_v1 {
  uint32_t struct_size;
  uint32_t api_version;
  uint64_t generation;
  uint64_t client_round_id;
  uint32_t mode;
  uint32_t format_id;
  uint32_t payload_bytes;
  uint32_t reserved0;
  uint64_t reserved[4];
};

struct gm_cuda_event_v1 {
  uint32_t struct_size;
  uint32_t api_version;
  uint64_t event_handle;
  uint64_t generation;
  uint64_t client_round_id;
  uint32_t event_kind;
  uint32_t format_id;
  uint32_t round_status;
  uint32_t payload_bytes;
  uint32_t item_count;
  uint32_t reserved0;
  uint64_t reserved[4];
};

struct gm_cuda_context_state_v1 {
  uint32_t struct_size;
  uint32_t api_version;
  uint32_t is_idle; /* 0 or 1, deliberately not a C/C++ bool. */
  uint32_t outstanding_events;
  uint64_t active_generation;
  uint64_t reserved[5];
};

typedef int32_t (GM_CUDA_CALL *gm_cuda_get_plugin_info_fn_v1)(
    struct gm_cuda_plugin_info_v1 *out_info);
typedef int32_t (GM_CUDA_CALL *gm_cuda_enumerate_devices_fn_v1)(
    uint32_t device_index,
    struct gm_cuda_device_info_v1 *out_info);
typedef int32_t (GM_CUDA_CALL *gm_cuda_create_context_fn_v1)(
    const struct gm_cuda_context_create_v1 *request,
    gm_cuda_context_handle_v1 *out_context);
typedef int32_t (GM_CUDA_CALL *gm_cuda_destroy_context_fn_v1)(
    gm_cuda_context_handle_v1 context);
typedef int32_t (GM_CUDA_CALL *gm_cuda_cancel_generation_fn_v1)(
    gm_cuda_context_handle_v1 context,
    uint64_t generation);
typedef int32_t (GM_CUDA_CALL *gm_cuda_submit_round_fn_v1)(
    gm_cuda_context_handle_v1 context,
    const uint8_t *round_bytes,
    uint32_t round_bytes_count);
typedef int32_t (GM_CUDA_CALL *gm_cuda_poll_event_fn_v1)(
    gm_cuda_context_handle_v1 context,
    struct gm_cuda_event_v1 *out_event);
typedef int32_t (GM_CUDA_CALL *gm_cuda_copy_event_payload_fn_v1)(
    gm_cuda_context_handle_v1 context,
    gm_cuda_event_handle_v1 event_handle,
    uint8_t *destination,
    uint32_t destination_bytes,
    uint32_t *out_bytes);
typedef int32_t (GM_CUDA_CALL *gm_cuda_release_event_fn_v1)(
    gm_cuda_context_handle_v1 context,
    gm_cuda_event_handle_v1 event_handle);
typedef int32_t (GM_CUDA_CALL *gm_cuda_get_context_state_fn_v1)(
    gm_cuda_context_handle_v1 context,
    struct gm_cuda_context_state_v1 *out_state);
typedef int32_t (GM_CUDA_CALL *gm_cuda_copy_last_error_fn_v1)(
    gm_cuda_context_handle_v1 context,
    char *destination,
    uint32_t destination_bytes,
    uint32_t *out_bytes);

struct gm_cuda_api_v1 {
  uint32_t struct_size;
  uint32_t api_version;
  uint64_t capabilities;
  gm_cuda_get_plugin_info_fn_v1 get_plugin_info;
  gm_cuda_enumerate_devices_fn_v1 enumerate_devices;
  gm_cuda_create_context_fn_v1 create_context;
  gm_cuda_destroy_context_fn_v1 destroy_context;
  gm_cuda_cancel_generation_fn_v1 cancel_generation;
  gm_cuda_submit_round_fn_v1 submit_round;
  gm_cuda_poll_event_fn_v1 poll_event;
  gm_cuda_copy_event_payload_fn_v1 copy_event_payload;
  gm_cuda_release_event_fn_v1 release_event;
  gm_cuda_get_context_state_fn_v1 get_context_state;
  gm_cuda_copy_last_error_fn_v1 copy_last_error;
};

typedef int32_t (GM_CUDA_CALL *gm_cuda_get_api_fn_v1)(
    uint32_t requested_api_version,
    struct gm_cuda_api_v1 *out_api);

#ifdef __cplusplus
} /* extern "C" */

static_assert(sizeof(void *) == 8,
              "GapMiner CUDA plugin ABI v1 requires x64");
static_assert(sizeof(gm_cuda_plugin_info_v1) == 184,
              "unexpected CUDA plugin info ABI layout");
static_assert(sizeof(gm_cuda_device_info_v1) == 200,
              "unexpected CUDA device info ABI layout");
static_assert(sizeof(gm_cuda_context_create_v1) == 72,
              "unexpected CUDA context ABI layout");
static_assert(sizeof(gm_cuda_round_envelope_v1) == 72,
              "unexpected CUDA round envelope ABI layout");
static_assert(sizeof(gm_cuda_event_v1) == 88,
              "unexpected CUDA event ABI layout");
static_assert(sizeof(gm_cuda_context_state_v1) == 64,
              "unexpected CUDA state ABI layout");
static_assert(sizeof(gm_cuda_api_v1) == 104,
              "unexpected CUDA function table ABI layout");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(void *) == 8,
               "GapMiner CUDA plugin ABI v1 requires x64");
_Static_assert(sizeof(struct gm_cuda_round_envelope_v1) == 72,
               "unexpected CUDA round envelope ABI layout");
#endif

#endif /* GAPMINER_CUDA_PLUGIN_ABI_V1_H */

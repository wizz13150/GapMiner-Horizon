# GapMiner GPU control sidecar

This is a separate system-controller lane. It does not change CRT, sieve,
PRP, work generation, result validation, journal, Stratum, or miner launch
code. The controller only observes physical NVIDIA devices and, when two
explicit gates are enabled, delegates optional power/clock actions to a
capability-aware backend. Miner duty-cycle pacing is a separate explicit
opt-in and is disabled by default.

## Proven source mechanism

The read-only WIZZ review found the requested path under
`C:\Users\wizz\stable-diffusion\aiyabot_next` (the requested
`aiyabot\_next` path is not present). The source mechanism was:

* `packages/aiya_core/aiya_core/gpu_power.py` — query
  `power.limit,power.min_limit,power.max_limit`, reject out-of-range values,
  run `nvidia-smi -i <selector> --power-limit <watts>`, then query again and
  report `verified` only when read-back is within 0.5 W;
* `extensions/comfy/aiya_thermal_guard.py` — map logical CUDA devices to the
  exact `CUDA_VISIBLE_DEVICES` selector, poll NVML with `nvidia-smi` fallback,
  use a trigger/release hysteresis state machine, and bound duty-cycle sleeps;
* the source telemetry path — retain UUID, temperature, power, fan, clocks,
  utilization and throttle reasons as structured health data.

## Adaptive graphics-clock lane

Each enabled device may provide a `clock` policy with an exact minimum,
conditioning ceiling, target ceiling and step. The state machine first holds
the conditioning ceiling until temperature is at or below
`temperature.condition_release_c` (83 C by default), then raises the ceiling
by one step per valid sample. At 84 C or either reported NVIDIA thermal
slowdown reason it immediately returns to the conditioning ceiling. Missing
temperature/throttle telemetry and any exact-UUID ownership mismatch block the
clock action and do not advance the persisted state.

The NVIDIA backend uses only `nvidia-smi -i <GPU-UUID> -lgc <min,max>` and
`nvidia-smi -i <GPU-UUID> -rgc`. A durable baseline records the driver-default
restore action before the first mutation; controller close restores it when
enabled. A write-ahead `pending` marker covers a crash between `-lgc` and
receipt persistence. The backend does not infer a clock lock from a mutable GPU
index.

The source files were read remotely without writing or launching anything.
Observed SHA-256 receipts on 2026-08-25 (WIZZ):

* `gpu_power.py`: `923CE54FB9E617DDD611500C361ADE6FA71923CD400E17F9929956BA2987C1B0`
* `aiya_thermal_guard.py`: `BD8D6ADE2D66820D719A0A57C1914B7351175DE3CB7BCB3DCF6654AF3B08F571`
* `telemetry.py`: `09D9DEA7B0D128A816D8C40CD311FABA06554F2447E9409872A51EE58F2229B4`

## Safety boundary

`live_mutations` defaults to `false`, and the CLI requires a second
`--allow-live` gate; both are required for a live process. In-process callers
must pass the equivalent `live_gate=True`. Tests use fake
backends only. Fan writes are explicitly
unsupported by the bundled `nvidia-smi` backend; telemetry may show fan speed,
but no unsupported command is guessed. Work pacing is a create-only handoff
which requires miner opt-in.

Every configured device is keyed by an exact `GPU-...` UUID. Inventory rows,
compute-process ownership, commands, state, telemetry, and restore receipts
retain that UUID; a mutable GPU index cannot authorize a control action.
Unknown ownership blocks control actions. A baseline is captured before a
device is changed and persisted atomically. `restore_on_exit` emits and, when
live mutation is authorized, applies a best-effort power/clock restore. Work
pacing is restored only when `work_pacing_enabled` is explicitly true. A
restore failure remains visible in durable JSONL telemetry.

The 82/84 C example remains the power/work lower/upper hysteresis band: enter
throttled mode at 84 C or a reported thermal slowdown; leave it only after
slowdown clears and temperature falls to 82 C. Clock conditioning uses the
separate 83 C release threshold. Missing telemetry never causes a new increase
of work, power or clock ceiling; the current state is held until a valid sample
arrives.

## Narrow UI handoff

`ui_api.py` exposes immutable `*.request.json` files for per-GPU enable/disable
and optional thermal/work settings, plus bounded response/state parsing. It is
not a shared UI page or a privileged HTTP endpoint. Responses must echo the
exact request ID and UUID and include controller evidence before they can be
reported as applied.

## Tests

From the GapMiner-Unified root:

```powershell
C:\Python314\python.exe -m unittest discover -s tools/gpu_control -p 'test_*.py' -v
```

The tests cover UUID parsing, duplicate inventory rejection, exact selector
commands, power-range/read-back verification, unsupported fan behavior,
hysteresis, adaptive clock steps and -lgc/-rgc restoration, ownership and
telemetry blocking, the double live gate, default-off pacing, dry-run behavior,
atomic baseline/restore, durable telemetry, create-only UI requests, response
identity, and bounded duplicate-key rejection.

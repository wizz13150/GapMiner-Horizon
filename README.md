# GapMiner Horizon

A graphical solo miner for Gapcoin on NVIDIA cards. Gapcoin blocks are large gaps between consecutive prime numbers; this miner searches them with CRT files, at every shift of the network.

![GapMiner Horizon](captures/mining.png)

## What it does

- Mines on the official Gapcoin network with your own wallet.
- Every shift from 14 to 1024. Tab 02 lets you pick the merit, the shift and the CRT file.
- 381 CRT files included, for merits 22, 25, 28 and 30. Add your own in one click.
- Accelerated engine for shift 512: about 128,000 intervals per second on average on an RTX 3090 held at 1500 MHz, with peaks of 135,000.
- The cascade, on by default at shift 512 with the file `crt-22m-s512-73p-768-f25.txt`: every row is scored after the sieve and only the most promising 20 % are tested, which keeps about 45 % of the gaps. About 450,000 to 590,000 rows per second on the same card.
- Live speed, current difficulty, gaps found and blocks, on one screen.

## Download

The ready-to-run miner (interface, engines, CRT files) is the archive `GapMiner-Horizon-2026-12-30-windows-x64.zip` on the [Releases](../../releases) page. Unzip it anywhere. This repository holds the sources, the launcher and the CRT files; the binaries are only in the archive.

## Start

1. Open your Gapcoin wallet and let it synchronize. `gapcoin.conf` needs `server=1`, `rpcuser` and `rpcpassword`.
2. Double-click `LANCER.cmd`. Always start from this file: it turns on the accelerations.
3. In tab 02, check the wallet, choose what to mine, then press **MINE WITH THIS CRT**.

![Configuration](captures/config.png)

Your wallet password is read from `gapcoin.conf` and never saved by the miner.

## CRT files

They live in `app/crt`, one folder per merit:

```
app/crt/M22/crt-22m-0512s-pdazzl.txt
app/crt/M30/...
```

The shift is read from the file name, the merit from the folder. Any subfolder works. Press **REFRESH** after adding files by hand.

## What a CRT file does, and what it does not

A CRT file empties a zone of numbers in advance (its `size`). It does not cap the gap: a gap runs freely past both ends of the zone, so no file limits the merit. A short zone makes blocks frequent; the numbers outside the zone are denser, so very long gaps are rarer there.

## Engines

| Folder | Shifts | Notes |
|---|---|---|
| `app/miner-cascade/x091` | 512, with `crt-22m-s512-73p-768-f25.txt` | The cascade; used when the cascade box is ticked |
| `app/miner` | 512, with `crt-22m-s512-73p-768-f25.txt` | Accelerated |
| `app/miner-cascade/288` to `1280` | 14 to 1024 | Every other CRT file: one engine per number size (256 bits + shift) |
| `app/miner-all-shifts` | 14 to 1024 | Every other CRT file, slower |

## Requirements

Windows 10 or 11, 64-bit, and an NVIDIA card. Tested on an RTX 3090.

## Source code

- `sources/interface-X007`: the interface (Qt 6, C++20).
- `sources/moteur-hote-X008`: the accelerated engine, host side.
- `sources/moteur-cuda-X010`: the accelerated engine, CUDA side.
- `sources/moteur-cascade-X091`: the cascade engine, CUDA side.

The interface builds with CMake, Ninja and GCC from MSYS2 (target `frontier-client-p0`). The CUDA engine builds with CUDA 12.8 and Visual Studio 2022.

## Credits and license

Based on GapMiner by Jonny Frey and the Gapcoin developers, GPL v3. The license is in `LICENSE`. CRT files by wizz, pdazzl and benxy031.

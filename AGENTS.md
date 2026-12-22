<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# AGENTS.md

Guide for automated agents working in `tinygrad-xyloNPU`. To install and try it, follow the quickstart in [README.md](README.md#quickstart-for-agents).

## Repository map

- `src`: the `ARIES` and `DXM1` devices for tinygrad 0.14.0. `native`: a small helper for dx-open-runtime.
- `verify-silicon.sh`: the test suite on the simulators, then on the cards.

## Standard commands

In the quickstart's environment, with the four NPU tools on `PATH` and `DX_RUNTIME_ROOT` set:

```sh
DEV=CPU python -m pytest -q -s tests
tests/verify-silicon-sim.sh
```

## Rules

- Stay in the default simulator mode. Ask the user before you set `ARIES_BACKEND_MODE=device` or `DXM1_BACKEND_MODE=device`, or run `./verify-silicon.sh` without `--sim-only`: those open a card, and the script needs a root shell.
- One process may use a card at a time. Check `fuser /dev/aries0 /dev/dxrt0` first.
- The cache in `XYLO_CACHE_DIR` holds the model's quantized weights. Don't upload or commit it.

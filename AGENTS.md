<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# AGENTS.md

Guide for automated agents working in `tinygrad-xyloNPU`. To install and try it, follow [docs/agent-quickstart.md](docs/agent-quickstart.md).

## Repository map

- `src` contains the `DXM1` device for tinygrad. `native` contains the DX-M1 chain helper for dx-open-runtime.
- `verify-silicon.sh`: the simulator and device test suite. Pass `--sim-only` to run the simulator suite.

## Standard commands

Use the quickstart environment with the NPU tools and `dxcc-sim` on `PATH`.

```sh
DEV=CPU python -m pytest -q -s tests
tests/verify-silicon-sim.sh
```

## Rules

- Stay in the default simulator mode. Ask the user before setting `DXM1_BACKEND_MODE=device` or running `./verify-silicon.sh` without `--sim-only`. Both open a card, and the script needs a root shell.
- One process may use a card at a time. Check `fuser /dev/dxrt0` first.
- The cache in `XYLO_CACHE_DIR` holds the model's quantized weights. Don't upload or commit it.

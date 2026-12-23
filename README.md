<!-- Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
    <img src="assets/hero-light.svg" alt="tinygrad-xyloNPU: tinygrad layers on Mobilint ARIES and DEEPX DX-M1" width="100%">
  </picture>
</p>

<h1 align="center">tinygrad-xyloNPU</h1>

<p align="center">
  <a href="https://github.com/XylolabsInc/tinygrad-xyloNPU/releases"><img src="https://img.shields.io/github/v/release/XylolabsInc/tinygrad-xyloNPU?color=0969da" alt="Latest release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-555555" alt="Apache-2.0 license"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.14%2B-555555" alt="Python 3.14 or newer"></a>
  <a href="https://github.com/tinygrad/tinygrad/releases/tag/v0.14.0"><img src="https://img.shields.io/badge/tinygrad-0.14.0-555555" alt="tinygrad 0.14.0"></a>
  <br>
  <a href="https://github.com/XylolabsInc/aries-open-suite"><img src="https://img.shields.io/badge/Mobilint%20ARIES-0969da" alt="Mobilint ARIES"></a>
  <a href="https://github.com/XylolabsInc/dx-open-suite"><img src="https://img.shields.io/badge/DEEPX%20DX--M1-0969da" alt="DEEPX DX-M1"></a>
</p>

This package adds two devices to stock tinygrad 0.14.0: `ARIES` for Mobilint ARIES and `DXM1` for DEEPX DX-M1. A matmul, Linear or small Conv2d (1x1 or 3x3 kernel, stride 1, one image) is quantized to 8 bits and becomes one NPU graph, together with its bias and ReLU. The CPU runs the rest of the model. You don't need a card to try it, because the graphs run in a simulator by default.

## Quickstart for humans

These steps are for Ubuntu or Debian on x86-64. They install clang, [uv](https://docs.astral.sh/uv/), the package, and two ARIES tools (`mxcc` and `aries-rt`, in `~/.local/bin`):

```sh
sudo apt install -y clang curl git
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
curl -fsSL https://raw.githubusercontent.com/XylolabsInc/aries-open-suite/main/scripts/install.sh | bash -s -- --prebuilt

git clone --branch v0.1.0 --depth 1 https://github.com/XylolabsInc/tinygrad-xyloNPU.git
cd tinygrad-xyloNPU
uv venv --python 3.14 venv && . venv/bin/activate
uv pip install .
```

Save this as `model.py`:

```python
import numpy as np
from tinygrad import Tensor
from tinygrad_xylo_npu import stats

x = Tensor(np.arange(6, dtype="f").reshape(2, 3))
w = Tensor(np.eye(3, 4, dtype="f"))
print((x @ w).numpy().round(2))
print(stats())
```

Run it on the ARIES simulator:

```sh
DEVICE=ARIES xylo-run model.py
```

```text
[[0. 1. 2. 0.]
 [3. 4. 5. 0.]]
{'compiles': 1, 'linear': 1, 'sim': 1}
```

The last line says that one linear layer was compiled and ran in the simulator. A `fallback` entry there counts the kernels that ran on the CPU instead. On the second run `compiles` becomes `disk_hits`, because the graph is cached.

For the DX-M1, install its tools too. `dxcc` and `dx_open_rt` come as binaries; the simulator is built from source with [Rust](https://rustup.rs) 1.100 or newer:

```sh
sudo apt install -y build-essential
curl -sSf https://sh.rustup.rs | sh -s -- -y
. "$HOME/.cargo/env"
curl -fsSL https://raw.githubusercontent.com/XylolabsInc/dx-open-suite/main/scripts/install.sh | bash -s -- --prebuilt
cargo install --locked --git https://github.com/XylolabsInc/dx-open-compiler --tag v0.3.1 --root ~/.local dxcc-sim
DEVICE=DXM1 xylo-run model.py
```

```text
[[-0.03  0.97  1.98  0.  ]
 [ 2.98  3.98  4.99  0.  ]]
{'compiles': 1, 'linear': 1, 'sim': 1}
```

To run on a real MLA100 or DX-M1 you need Linux, the card's driver and `fuser` (package `psmisc`); [Run a model](#run-a-model) has the settings.

## Quickstart for agents

Start Claude Code, Codex or another coding agent in an empty folder and paste this:

```text
Set up https://github.com/XylolabsInc/tinygrad-xyloNPU for me.
Read README.md, AGENTS.md and docs/agent-quickstart.md there first, then follow
docs/agent-quickstart.md. Show me the real output of the smoke test. It should be:
{'compiles': 1, 'linear': 1, 'sim': 1} True
Ask me before you use sudo, install a driver or open a card.
```

[docs/agent-quickstart.md](docs/agent-quickstart.md) has the host checks, install steps with fixed versions, the full test suite and fixes for common errors.

## Run a model

```sh
DEVICE=ARIES xylo-run model.py
DEVICE=DXM1 xylo-run model.py
```

For use inside a Python program, keep construction and realization in the same context. Inspect the counters after realization.

```python
import numpy as np
from tinygrad import Tensor
from tinygrad_xylo_npu import stats, use

with use("ARIES"):
    x = Tensor(np.arange(21, dtype="f").reshape(3, 7))
    w = Tensor(np.eye(7, 11, dtype="f"))
    print((x @ w).numpy())
    print(stats())
```

Stock tinygrad reads `DEV`. The launcher and `use()` select `DEV` and set `NOOPT=1` and `BEAM=0` to preserve index expressions. Direct execution also works with `DEV=DXM1 NOOPT=1 BEAM=0 python model.py`. Unrolled or vectorized kernels may take the CPU path. Realize parameters before inference so the scheduler can separate initialization from projection.

To use a card, set `ARIES_BACKEND_MODE=device` or `DXM1_BACKEND_MODE=device` before opening the device on Linux. Each backend checks its character device and calls `fuser` before dispatch. Missing tools, busy devices and runtime failures raise errors. Set `XYLO_CACHE_DIR` to choose a private directory for compiled graphs containing quantized weights. The default is `$XDG_CACHE_HOME/tinygrad-xylo` or `~/.cache/tinygrad-xylo`.

## Freeze a DX-M1 chain

For a static sequence of two or more 2D Linear blocks, pass a pure function and a representative input. The function must return a single tensor. Use realized parameters and leave intermediate tensors lazy. A fresh chain is needed after a parameter change or a change to the input shape or calibration range.

```python
from tinygrad import Tensor, nn
from tinygrad_xylo_npu import use
from tinygrad_xylo_npu.chain import freeze_chain

with use("DXM1"):
    a, b = nn.Linear(23, 47), nn.Linear(47, 13)
    a.weight.realize(a.bias, b.weight, b.bias)
    x = Tensor.randn(5, 23).realize()
    chain = freeze_chain(lambda z: b(a(z).relu()), x)
    print(chain.device_bytes, chain(x).numpy())
```

This needs `xylo-dx-chain`, which `native/build.sh` links from a [dx-open-runtime](https://github.com/XylolabsInc/dx-open-runtime) checkout:

```sh
git clone --branch v0.6.0 --depth 1 https://github.com/XylolabsInc/dx-open-runtime.git ../dx-open-runtime
cargo fetch --locked --manifest-path ../dx-open-runtime/runtime/Cargo.toml
bash native/build.sh ../dx-open-runtime ~/.local/bin
```

The adapter plans memory offline. In device mode the runtime selects a resident chain or serial submissions according to layout and driver support. The `device_resident=true` and `device_resident=false` counters record the runtime's decision.

## Hardware checks

| Target | Checks | Result |
| --- | --- | --- |
| Mobilint ARIES (MLA100, `/dev/aries0`) | 17 pure device-only NPU graphs (`host_ops=0`, `npu_mac_pct=100.0%`) across `MatMul`, `Linear`, `Conv2d`, `MLP`, `Transformer`, and `TinyJit` | `17/17` bit-exact vs `CpuSim` (`cos=1.000000`, `max_abs=0`, `0.079-0.179 ms` NPU time) |
| DEEPX DX-M1 (`/dev/dxrt0`) | 16 pure device-only NPU graphs (`host_ops=0`) across all six workload families | `16/16` bit-exact vs `dxcc-sim` (`cos=1.000000`, `max_abs=0`) |
| Host simulators | 48 end-to-end pytest cases against `tinygrad` CPU FP32 | `48/48` passed (min W8 cosine `0.999961` ARIES, `0.999783` DX-M1) |

## License

[Apache-2.0](LICENSE). See [NOTICE](NOTICE). Related runtime: [xyloNPU](https://github.com/XylolabsInc/xyloNPU).

## Trademarks

Independent community projects; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. or Mobilint, Inc. DEEPX, DX-M1, Mobilint, and ARIES are trademarks or registered trademarks of their respective owners.

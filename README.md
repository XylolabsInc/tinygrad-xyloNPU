<!-- Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
    <img src="assets/hero-light.svg" alt="tinygrad-xyloNPU: tinygrad layers on DEEPX DX-M1" width="100%">
  </picture>
</p>

<h1 align="center">tinygrad-xyloNPU</h1>

<p align="center">
  <a href="https://github.com/XylolabsInc/tinygrad-xyloNPU/releases"><img src="https://img.shields.io/github/v/release/XylolabsInc/tinygrad-xyloNPU?color=0969da" alt="Latest release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-555555" alt="Apache-2.0 license"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.14%2B-555555" alt="Python 3.14 or newer"></a>
  <a href="https://github.com/tinygrad/tinygrad/releases/tag/v0.15.0"><img src="https://img.shields.io/badge/tinygrad-0.15.0-555555" alt="tinygrad 0.15.0"></a>
  <br>
  <a href="https://github.com/XylolabsInc/dx-open-suite"><img src="https://img.shields.io/badge/DEEPX%20DX--M1-0969da" alt="DEEPX DX-M1"></a>
</p>

This package adds `DXM1` for DEEPX DX-M1, `TENSIX` for one Tenstorrent Blackhole chip and `QCS6490` for the QCS6490 DragonWing to tinygrad 0.15.0. A supported matmul, Linear or Conv2d (1x1 or 3x3 kernel, stride 1, one image) becomes one NPU graph with any matching bias and ReLU. The CPU runs the rest of the model. DX-M1 and QCS6490 use 8-bit weights. DX-M1 and Tensix default to their simulators; for QCS6490, see the [setup and example](docs/qcs6490.md).

Does not support Mobilint NPUs.

## Quickstart with agents

Give your coding agent this prompt:

```text
Set up https://github.com/XylolabsInc/tinygrad-xyloNPU by following its docs/agent-quickstart.md
```

## Slowstart for humans

### Run on DX-M1

These steps are for Ubuntu or Debian on x86-64. They install clang, [uv](https://docs.astral.sh/uv/), and the package. The tool installers put `dxcc` and `dxcc-sim` 0.5.1 and `dx_open_rt` 0.7.4 in `~/.local/bin`.

```sh
sudo apt update && sudo apt install -y clang curl git
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
curl -fsSL https://raw.githubusercontent.com/XylolabsInc/xylo-npu-compiler/v0.5.1/scripts/install.sh | bash -s -- --prebuilt --version v0.5.1
curl -fsSL https://raw.githubusercontent.com/XylolabsInc/xylo-npu-runtime/v0.7.4/scripts/install.sh | bash -s -- --prebuilt --version v0.7.4

git clone --branch v0.5.0 --depth 1 https://github.com/XylolabsInc/tinygrad-xyloNPU.git
cd tinygrad-xyloNPU
uv venv --python 3.15 venv && . venv/bin/activate
uv pip install .
```

#### Example model

Save this as `model.py`.

```python
import numpy as np
from tinygrad import Tensor
from tinygrad_xylo_npu import stats

x = Tensor(np.arange(6, dtype="f").reshape(2, 3))
w = Tensor(np.eye(3, 4, dtype="f"))
print((x @ w).numpy().round(2))
print(stats())
```

Run it on the DX-M1 simulator.

```sh
DEVICE=DXM1 xylo-run model.py
```

```text
[[-0.03  0.97  1.98  0.  ]
 [ 2.98  3.98  4.99  0.  ]]
{'compiles': 1, 'linear': 1, 'sim': 1}
```

The last line shows that one linear layer compiled and ran in the simulator. The `fallback` counter tracks CPU kernels. On the second run, `disk_hits` counts the cached graph lookup.

### Run on Tensix

Follow the [Tensix setup](docs/tensix.md), then run the [example model](#example-model) on Blackhole ttsim.

```sh
DEVICE=TENSIX xylo-run model.py
```

### Run on QCS6490 DragonWing

Follow the [QCS6490 DragonWing setup](docs/qcs6490.md), then run the [example model](#example-model) on the board.

```sh
DEVICE=QCS6490 xylo-run model.py
```

## Run a model

For use inside a Python program, keep construction and realization in the same context. Inspect the counters after realization.

```python
import numpy as np
from tinygrad import Tensor
from tinygrad_xylo_npu import stats, use

with use("DXM1"):
    x = Tensor(np.arange(21, dtype="f").reshape(3, 7))
    w = Tensor(np.eye(7, 11, dtype="f"))
    print((x @ w).numpy())
    print(stats())
```

Stock tinygrad reads `DEV`. The launcher and `use()` select `DEV` and set `NOOPT=1` and `BEAM=0` to preserve index expressions. Direct execution also works with `DEV=DXM1 NOOPT=1 BEAM=0 python model.py`. Unrolled or vectorized kernels may take the CPU path. Realize parameters before inference so the scheduler can separate initialization from projection.

To use a card, install the DX-M1 driver and `fuser` (package `psmisc`) on Linux, then set `DXM1_BACKEND_MODE=device`. The backend checks `/dev/dxrt0` and calls `fuser` before dispatch. Missing tools, a busy device and runtime failures raise errors. Set `XYLO_CACHE_DIR` to choose a private directory for compiled graphs containing quantized weights. The default is `$XDG_CACHE_HOME/tinygrad-xylo` or `~/.cache/tinygrad-xylo`.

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

Device mode needs the `xylo-dx-chain` helper. For offline memory planning in simulator mode, you can install it too. The helper comes from this repository's `native/build.sh` and links against a [xylo-npu-runtime](https://github.com/XylolabsInc/xylo-npu-runtime) checkout. This optional step needs Rust 1.100 or newer.

```sh
git clone --branch v0.7.4 --depth 1 https://github.com/XylolabsInc/xylo-npu-runtime.git ../dx-open-runtime
cargo fetch --locked --manifest-path ../dx-open-runtime/runtime/Cargo.toml
bash native/build.sh ../dx-open-runtime ~/.local/bin
```

The adapter plans memory offline when the helper is present. In simulator mode without the helper, `device_bytes` is `None` and the chain still runs. In device mode the runtime selects a resident chain or serial submissions according to layout and driver support. The `device_resident=true` and `device_resident=false` counters record the runtime's decision.

## Hardware checks

| Target | Checks | Result |
| --- | --- | --- |
| DEEPX DX-M1 (`/dev/dxrt0`) | 16 device-only NPU graphs (`host_ops=0`) across `MatMul`, `Linear`, `Conv2d`, `MLP`, `Transformer`, and `TinyJit` | `16/16` bit-exact vs `dxcc-sim` (`cos=1.000000`, `max_abs=0`) |
| Host simulator | 25 end-to-end pytest cases against `tinygrad` CPU FP32 | `25/25` passed (min W8 cosine `0.999783`) |

## License

[Apache-2.0](LICENSE). See [NOTICE](NOTICE). Related runtime: [xyloNPU](https://github.com/XylolabsInc/xyloNPU).

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.

Independent community project; not affiliated with, endorsed by, or sponsored by Tenstorrent Inc. Tenstorrent, Tensix, Blackhole, and Wormhole are trademarks or registered trademarks of Tenstorrent Inc.

Independent community project; not affiliated with, endorsed by, or sponsored by Qualcomm Incorporated. Qualcomm, Dragonwing, and Hexagon are trademarks or registered trademarks of Qualcomm Incorporated.

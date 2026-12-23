<!-- Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# tinygrad-xyloNPU

Run static W8 projections in tinygrad 0.14.0 on Mobilint ARIES or DEEPX DX-M1. The default mode runs the compiled graphs in the host simulators. tinygrad's Clang kernels handle the rest of the model.

## Quickstart

This package adds `ARIES` and `DXM1` devices to stock tinygrad 0.14.0. Each static W8 projection (a matmul, Linear or Conv2d, with optional bias and ReLU) compiles to one NPU graph, and tinygrad's Clang kernels run everything else on the CPU. Without hardware, the graphs run in the host simulators.

```sh
git clone --branch v0.1.0 --depth 1 https://github.com/XylolabsInc/tinygrad-xyloNPU.git
cd tinygrad-xyloNPU
uv venv --python 3.14 venv && . venv/bin/activate
```

1. `uv pip install '.[test]'` installs tinygrad 0.14.0 and puts the two device modules next to tinygrad's own runtime modules, which is how `DEV=ARIES` finds them.
2. The four `cargo build` commands in [docs/agent-quickstart.md](docs/agent-quickstart.md#steps) build the tools the backends call as subprocesses: `mxcc` from [aries-open-compiler](https://github.com/XylolabsInc/aries-open-compiler), `aries-rt` from [aries-open-runtime](https://github.com/XylolabsInc/aries-open-runtime), `dxcc` and `dxcc-sim` from [dx-open-compiler](https://github.com/XylolabsInc/dx-open-compiler), and `dx_open_rt` from [dx-open-runtime](https://github.com/XylolabsInc/dx-open-runtime).
3. `native/build.sh` links `xylo-dx-chain` against the dx-open-runtime build. [Freeze a DX-M1 chain](#freeze-a-dx-m1-chain) uses it.
4. Continue with [Run a model](#run-a-model).

[docs/agent-quickstart.md](docs/agent-quickstart.md) has a prompt for coding agents, the host checks and the common failures.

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

Set `ARIES_BACKEND_MODE=device` or `DXM1_BACKEND_MODE=device` before opening the device on Linux. Each backend checks its character device and calls `fuser` before dispatch. Missing tools, busy devices and runtime failures raise errors. Set `XYLO_CACHE_DIR` to choose a private directory for compiled graphs containing quantized weights. The default is `$XDG_CACHE_HOME/tinygrad-xylo` or `~/.cache/tinygrad-xylo`.

## Freeze a DX-M1 chain

For a static sequence of 2D Linear blocks, pass a pure function and a representative input. The function must return a single tensor. Use realized parameters and leave intermediate tensors lazy. A fresh chain is needed after a parameter change or a change to the input shape or calibration range.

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

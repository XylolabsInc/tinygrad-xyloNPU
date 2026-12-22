<!-- Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# tinygrad-xyloNPU

Run static W8 projections in tinygrad 0.14.0 on Mobilint ARIES or DEEPX DX-M1. The default mode runs the compiled graphs in the host simulators. tinygrad's Clang kernels handle the rest of the model.

## How to start with agents

Start Claude Code, Codex, Antigravity or another coding agent in an empty folder and paste this:

```text
Set up https://github.com/XylolabsInc/tinygrad-xyloNPU for me.
1. Read its README.md and AGENTS.md on GitHub first; the quickstart clones the repository itself.
2. Run the prerequisite checks and tell me what is missing before you install anything.
3. Follow "Quickstart (for agents)" in the README with the release it names. Note: building the four NPU tools takes a while and about 5 GB.
4. Run the smoke test. It should end with:
   {'compiles': 1, 'linear': 1, 'sim': 1} True
5. Show me the real output, say whether it matches, and list what you installed and where.
Ask me before you use sudo, install or load a driver, or open a card.
```

Then ask for what you need, for example:

- "Run my tinygrad script with DEVICE=ARIES and show me how many layers went to the NPU simulator."
- "Freeze a stack of Linear layers into one DX-M1 chain and compare it with the CPU result."

The default mode uses the host simulators. Device mode needs an idle MLA100 or DX-M1 and a root shell for the full check, and the agent asks first. While cloning a release, git may warn that the tag "is not a commit"; that is harmless. [AGENTS.md](AGENTS.md) has the rules for working on the code.

## Quickstart (for agents)

Last run on Linux x86_64 with Python 3.14.0, clang 23.1.7, Rust 1.100.1 and uv 0.9.8. The default `sim` mode runs every compiled graph in the host simulators, so no NPU is needed.

```sh
uname -sm                # Linux x86_64; device mode needs Linux
uv --version             # uv 0.9.8 in the last run
uv python find 3.14      # a CPython 3.14 path (requires-python >=3.14); uv venv downloads one if missing
clang --version          # any clang; tinygrad 0.14.0 compiles its CPU kernels with it
rustc --version          # rustc 1.100 or newer (dx-open-runtime sets rust-version 1.100)
df -Pk "${TMPDIR:-/tmp}" | awk 'NR==2 {print ($4 >= 8388608) ? "disk-ok" : "need 8 GiB"}'   # disk-ok
ls -l /dev/aries0 /dev/dxrt0   # needs the device: two character devices (crw-...)
```

There is no release tag yet, so install from `main`. `pyproject.toml` pins `tinygrad==0.14.0`. The NPU tools build at fixed commits with each repo's `Cargo.lock` (`--locked`).

```sh
git clone https://github.com/XylolabsInc/tinygrad-xyloNPU.git && cd tinygrad-xyloNPU
uv venv --python 3.14 venv && . venv/bin/activate
uv pip install '.[test]'

tools=$(mktemp -d "${TMPDIR:-/tmp}/xylo-tools.XXXXXX")
for pin in aries-open-compiler@f33ae3e aries-open-runtime@4497e29 dx-open-compiler@fcf8c19 dx-open-runtime@d14a0da; do
  repo=${pin%@*}
  git clone -q --filter=blob:none "https://github.com/XylolabsInc/$repo.git" "$tools/$repo"
  git -C "$tools/$repo" -c advice.detachedHead=false checkout -q "${pin#*@}"
done
cargo build --locked --target-dir "$tools/target" --manifest-path "$tools/aries-open-compiler/Cargo.toml" --bin mxcc
cargo build --locked --target-dir "$tools/target" --manifest-path "$tools/aries-open-runtime/Cargo.toml" --bin aries-rt
cargo build --locked --target-dir "$tools/target" --manifest-path "$tools/dx-open-compiler/Cargo.toml" --bin dxcc --bin dxcc-sim
cargo build --locked --target-dir "$tools/target" --manifest-path "$tools/dx-open-runtime/runtime/Cargo.toml" --bin dx_open_rt
export PATH="$tools/target/debug:$PATH" DX_RUNTIME_ROOT="$tools/dx-open-runtime"
bash native/build.sh "$DX_RUNTIME_ROOT" "$VIRTUAL_ENV/bin"
```

Smoke test, a 3x7 by 7x11 matmul on the ARIES host simulator:

```sh
XYLO_CACHE_DIR="$tools/graphs" python - <<'EOF'
import numpy as np
from tinygrad import Tensor
from tinygrad_xylo_npu import stats, use

with use("ARIES"):
    y = (Tensor(np.arange(21, dtype="f").reshape(3, 7)) @ Tensor(np.eye(7, 11, dtype="f"))).numpy()
    print(stats(), np.abs(y[:, :7] - np.arange(21).reshape(3, 7)).max() < 0.01)
EOF
# {'compiles': 1, 'linear': 1, 'sim': 1} True
# A rerun reads the cached graph: {'disk_hits': 1, 'linear': 1, 'sim': 1} True
```

Full host-simulator suite, both backends:

```sh
DEV=CPU python -m pytest -q -s tests | tail -1    # 3 to 5 minutes
# 48 passed in 196.16s (0:03:16)
tests/verify-silicon-sim.sh | tail -1    # the same suite from a fresh venv in a scratch directory, about 12 minutes
# PASS: verify-silicon.sh --sim-only
```

`tests/verify-silicon-sim.sh` prints `SKIP: ... is missing ...` and exits 0 when a tool or `DX_RUNTIME_ROOT` is missing.

Needs the device. From a root shell with the same `PATH` and `DX_RUNTIME_ROOT`, `verify-silicon.sh` runs the suite on the simulators and then on `/dev/aries0` and `/dev/dxrt0`. It takes a lock and uses `fuser` to check that both devices are idle before and after the device run:

```sh
./verify-silicon.sh
```

Common failures:

- `FileNotFoundError: [Errno 2] No such file or directory: 'clang'` → install clang and put it on `PATH`; tinygrad compiles every CPU kernel with it.
- `FileNotFoundError: mxcc is required on PATH` (or `aries-rt`, `dxcc`, `dxcc-sim`, `dx_open_rt`, `xylo-dx-chain`) → `export PATH="$tools/target/debug:$PATH"`, and run `native/build.sh` for `xylo-dx-chain`.
- `FileNotFoundError: missing NPU character device /dev/aries0` (or `/dev/dxrt0`) → unset `ARIES_BACKEND_MODE` and `DXM1_BACKEND_MODE` to use the simulators.
- `RuntimeError: cannot confirm /dev/aries0 is idle` → another process holds the device; `fuser -v /dev/aries0` names it.
- `RuntimeError: corrupt cached artifact` → delete the named hash directory under `XYLO_CACHE_DIR`.
- `error: cannot create the lock file ... because --locked was passed to prevent this` → the clone is at a commit without a `Cargo.lock`; rerun the `git checkout` line for the pinned commit.

Outputs:

- `venv/` in the clone: tinygrad 0.14.0 and this package. `ops_aries.py` and `ops_dxm1.py` land in `venv/lib/python3.14/site-packages/tinygrad/runtime/`, and `xylo-run` and `xylo-dx-chain` in `venv/bin/`.
- `$tools/target/debug/`: `mxcc`, `aries-rt`, `dxcc`, `dxcc-sim` and `dx_open_rt`. The debug build tree takes about 5 GB. Crate downloads go to `$CARGO_HOME` (default `~/.cargo`).
- Compiled NPU graphs, which contain the quantized weights: `XYLO_CACHE_DIR`, default `$XDG_CACHE_HOME/tinygrad-xylo` or `~/.cache/tinygrad-xylo`, one directory per content hash. The tests use a pytest temporary directory instead.
- tinygrad's kernel cache: `CACHEDB`, default `$XDG_CACHE_HOME/tinygrad/cache.db`, or `~/.cache/tinygrad/cache.db` on Linux.

### Slow start (for humans)

This package adds `ARIES` and `DXM1` devices to stock tinygrad 0.14.0. Each static W8 projection (a matmul, Linear or Conv2d, with optional bias and ReLU) compiles to one NPU graph, and tinygrad's Clang kernels run everything else on the CPU. Without hardware, the graphs run in the host simulators.

1. `uv pip install '.[test]'` installs tinygrad 0.14.0 and puts the two device modules next to tinygrad's own runtime modules, which is how `DEV=ARIES` finds them.
2. The four `cargo build` commands build the tools the backends call as subprocesses: `mxcc` from [aries-open-compiler](https://github.com/XylolabsInc/aries-open-compiler), `aries-rt` from [aries-open-runtime](https://github.com/XylolabsInc/aries-open-runtime), `dxcc` and `dxcc-sim` from [dx-open-compiler](https://github.com/XylolabsInc/dx-open-compiler), and `dx_open_rt` from [dx-open-runtime](https://github.com/XylolabsInc/dx-open-runtime).
3. `native/build.sh` links `xylo-dx-chain` against the dx-open-runtime build. [Freeze a DX-M1 chain](#freeze-a-dx-m1-chain) uses it.
4. Continue with [Run a model](#run-a-model).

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

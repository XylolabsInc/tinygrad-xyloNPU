# Set up tinygrad-xyloNPU with a coding agent

Give your coding agent this prompt:

```text
Set up https://github.com/XylolabsInc/tinygrad-xyloNPU by following its docs/agent-quickstart.md
```

Start it in an empty folder.

## For the agent

- Ask the user before you use sudo, install or load a driver, or open a card.
- Read [README.md](../README.md) and [AGENTS.md](../AGENTS.md) first. The steps below clone the default branch.
- Run the prerequisite checks. If something is missing, tell the user and ask before you install it. If not, carry on without asking. Skip everything marked "needs the device" unless the user wants to use a card.
- Follow [Steps](#steps) through the ARIES smoke test. The installers download and verify the Linux x86-64 release binaries. Stop after the smoke test. Its last line should match this output.

  ```text
  {'compiles': 1, 'linear': 1, 'sim': 1} True
  ```

- Show the user the real output, say whether it matches, and list what you installed and where.

## What to ask for next

- "Run my tinygrad script with DEVICE=ARIES and show me how many layers went to the NPU simulator."
- "Freeze a stack of Linear layers into one DX-M1 chain and compare it with the CPU result."

The default mode uses the host simulators. Device mode needs an idle MLA100 or DX-M1 and a root shell for the full check.

## Steps

Last run on Linux x86_64 with Python 3.15.3, clang 18.1.3 and uv 0.14.0. The default `sim` mode runs every compiled graph in the host simulators, so no NPU is needed.

```sh
uname -sm                # Linux x86_64 for the release binaries
git --version            # any git
uv --version             # uv 0.14.0 in the last run
uv python find 3.15      # uv venv can download CPython 3.15 if it is missing
clang --version          # tinygrad 0.15.0 compiles CPU kernels with clang
command -v curl tar sha256sum  # download, unpack and verify the tool releases
ls -l /dev/aries0 /dev/dxrt0   # needs the device: two character devices (crw-...)
```

Install from the `v0.2.0` tag. `pyproject.toml` pins `tinygrad==0.15.0`. The ARIES installer fetches the latest release binaries. The smoke test and suite used `mxcc` 0.9.0 and `aries-rt` 0.12.0. The DX installers below select `dxcc` 0.5.0 and `dx_open_rt` 0.7.4.

```sh
git clone --branch v0.2.0 --depth 1 https://github.com/XylolabsInc/tinygrad-xyloNPU.git && cd tinygrad-xyloNPU
uv venv --python 3.15 venv && . venv/bin/activate
uv pip install '.[test]'

export PATH="$HOME/.local/bin:$PATH"
curl -fsSL https://raw.githubusercontent.com/XylolabsInc/mblt-open-suite/main/scripts/install.sh | bash -s -- --prebuilt
curl -fsSL https://raw.githubusercontent.com/XylolabsInc/dx-open-compiler/v0.5.0/scripts/install.sh | bash -s -- --prebuilt --version v0.5.0
curl -fsSL https://raw.githubusercontent.com/XylolabsInc/dx-open-runtime/v0.7.4/scripts/install.sh | bash -s -- --prebuilt --version v0.7.4
```

Smoke test, a 3x7 by 7x11 matmul on the ARIES host simulator:

```sh
smoke_cache=$(mktemp -d "${TMPDIR:-/tmp}/xylo-smoke.XXXXXX")
XYLO_CACHE_DIR="$smoke_cache" python - <<'EOF'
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

The full host-simulator suite runs both backends. It needs `dxcc-sim` on `PATH` for DX-M1 graph checks and execution. The simulator ships as source. For `dxcc-sim` 0.4.0, used here, you need the [dx-open-compiler v0.4.0 source](https://github.com/XylolabsInc/dx-open-compiler/tree/v0.4.0/crates/dxcc-sim), Rust 1.98 or newer, and a C linker.

```sh
sudo apt install -y build-essential
curl -sSf https://sh.rustup.rs | sh -s -- -y
. "$HOME/.cargo/env"
cargo install --locked --git https://github.com/XylolabsInc/dx-open-compiler --tag v0.4.0 --root ~/.local dxcc-sim
set -o pipefail
DEV=CPU python -m pytest -q -s tests | tail -1
# 48 passed in 30.40s
tests/verify-silicon-sim.sh | tail -1    # the same suite from a fresh Python 3.15 venv in a scratch directory
# PASS: verify-silicon.sh --sim-only
```

`tests/verify-silicon-sim.sh` prints `SKIP: ... is missing ...` and exits 0 when `uv`, `clang`, `mxcc`, `aries-rt`, `dxcc`, `dxcc-sim` or `dx_open_rt` is missing.

Needs the device. From a root shell with the same tools on `PATH`, plus [`xylo-dx-chain`](../README.md#freeze-a-dx-m1-chain), `flock` and `fuser`, `verify-silicon.sh` runs the suite on the simulators and then on `/dev/aries0` and `/dev/dxrt0`. It takes a lock and uses `fuser` to check that both devices are idle before and after the device run.

```sh
./verify-silicon.sh
```

Common failures:

- `FileNotFoundError: [Errno 2] No such file or directory: 'clang'` → install clang and put it on `PATH`; tinygrad compiles every CPU kernel with it.
- `FileNotFoundError: mxcc is required on PATH` (or `aries-rt`, `dxcc`, `dxcc-sim`, `dx_open_rt`, `xylo-dx-chain`) → add `~/.local/bin` and the directory containing `dxcc-sim` to `PATH`. For the device chain, see [Freeze a DX-M1 chain](../README.md#freeze-a-dx-m1-chain).
- `FileNotFoundError: missing NPU character device /dev/aries0` (or `/dev/dxrt0`) → unset `ARIES_BACKEND_MODE` and `DXM1_BACKEND_MODE` to use the simulators.
- `RuntimeError: cannot confirm /dev/aries0 is idle` → use `fuser -v /dev/aries0` to look for other processes or check the error from `fuser`.
- `RuntimeError: corrupt cached artifact` → delete the named hash directory under `XYLO_CACHE_DIR`.
- `error: cannot create the lock file ... because --locked was passed to prevent this` → for a source build of `dxcc-sim` or `xylo-dx-chain`, use the corresponding release checkout with its `Cargo.lock`.

Outputs:

- `venv/` in the clone contains tinygrad 0.15.0 and this package. `ops_aries.py` and `ops_dxm1.py` land in `venv/lib/python3.15/site-packages/tinygrad/runtime/`, and `xylo-run` lands in `venv/bin/`.
- `~/.local/bin/` contains `mxcc`, `aries-rt`, `dxcc` and the `dx_open_*` runtime tools. Supply `dxcc-sim` separately on `PATH`. The optional device chain instructions install `xylo-dx-chain` in `~/.local/bin/`.
- Compiled NPU graphs, which contain the quantized weights, go in `XYLO_CACHE_DIR`, one directory per content hash. The default is `$XDG_CACHE_HOME/tinygrad-xylo` or `~/.cache/tinygrad-xylo`. The smoke test uses `$smoke_cache`, and the tests use temporary directories.
- tinygrad's kernel cache: `CACHEDB`, default `$XDG_CACHE_HOME/tinygrad/cache.db`, or `~/.cache/tinygrad/cache.db` on Linux.

# Set up tinygrad-xyloNPU with a coding agent

Give your coding agent this prompt:

```text
Set up https://github.com/XylolabsInc/tinygrad-xyloNPU by following its docs/agent-quickstart.md
```

Start it in an empty folder.

For Tenstorrent Blackhole, follow the [Tensix setup](tensix.md). For the QCS6490 DragonWing, follow the [QCS6490 setup](qcs6490.md).

## For the agent

- Ask the user before you use sudo, install or load a driver, or open a card.
- Read [README.md](../README.md) and [AGENTS.md](../AGENTS.md) first.
- Run the prerequisite checks. If something is missing, tell the user and ask before you install it. If not, carry on without asking. Skip everything marked "needs the device" unless the user wants to use a card.
- Follow [Steps](#steps) through the DX-M1 smoke test. The installers download and verify the Linux x86-64 tools. Stop after the smoke test. Its last line should match this output.

  ```text
  {'compiles': 1, 'linear': 1, 'sim': 1} True
  ```

- Show the user the real output, say whether it matches, and list what you installed and where.

## What to ask for next

- "Run my tinygrad script with DEVICE=DXM1 and show me how many layers went to the simulator."
- "Freeze a stack of Linear layers into one DX-M1 chain and compare it with the CPU result."

The default mode uses the host simulator. The full device check needs an idle DX-M1 and a root shell.

## Steps

The DX-M1 tools below run on Linux x86-64.

```sh
uname -sm                # Linux x86_64 for the release tools
git --version            # any git
uv --version
uv python find 3.15      # uv venv can download CPython 3.15 if it is missing
clang --version          # tinygrad 0.15.0 compiles CPU kernels with clang
command -v curl tar sha256sum  # download, unpack and verify the tool releases
ls -l /dev/dxrt0         # needs the device: a character device (crw-...)
```

Install from the `v0.5.0` tag. `pyproject.toml` pins `tinygrad==0.15.0`. The installers below select `dxcc` and `dxcc-sim` 0.5.1 and `dx_open_rt` 0.7.4.

```sh
git clone --branch v0.5.0 --depth 1 https://github.com/XylolabsInc/tinygrad-xyloNPU.git && cd tinygrad-xyloNPU
uv venv --python 3.15 venv && . venv/bin/activate
uv pip install '.[test]'

export PATH="$HOME/.local/bin:$PATH"
curl -fsSL https://raw.githubusercontent.com/XylolabsInc/xylo-npu-compiler/v0.5.1/scripts/install.sh | bash -s -- --prebuilt --version v0.5.1
curl -fsSL https://raw.githubusercontent.com/XylolabsInc/xylo-npu-runtime/v0.7.4/scripts/install.sh | bash -s -- --prebuilt --version v0.7.4
```

Run a matmul on the DX-M1 simulator.

```sh
smoke_cache=$(mktemp -d "${TMPDIR:-/tmp}/xylo-smoke.XXXXXX")
XYLO_CACHE_DIR="$smoke_cache" python - <<'EOF'
import numpy as np
from tinygrad import Tensor
from tinygrad_xylo_npu import stats, use

with use("DXM1"):
    x = np.arange(24, dtype="f").reshape(3, 8) / 24
    y = (Tensor(x) @ Tensor(np.eye(8, dtype="f"))).numpy()
    print(stats(), np.allclose(y, x, atol=0.02))
EOF
# {'compiles': 1, 'linear': 1, 'sim': 1} True
# A rerun reads the cached graph: {'disk_hits': 1, 'linear': 1, 'sim': 1} True
```

The host simulator suite uses `dxcc-sim` for graph checks and execution.

```sh
set -o pipefail
DEV=CPU python -m pytest -q -s tests/test_backends.py | tail -1
tests/verify-silicon-sim.sh | tail -1    # the same suite from a fresh Python 3.15 venv in a scratch directory
# PASS: verify-silicon.sh --sim-only
```

`tests/verify-silicon-sim.sh` prints `SKIP: ... is missing ...` and exits 0 when `uv`, `clang`, `dxcc`, `dxcc-sim` or `dx_open_rt` is missing.

Needs the device. From a root shell with the same tools on `PATH`, plus [`xylo-dx-chain`](../README.md#freeze-a-dx-m1-chain), `flock` and `fuser`, `verify-silicon.sh` runs the suite on the simulator and then on `/dev/dxrt0`. It takes a lock and uses `fuser` to check that the device is idle before and after the device run.

```sh
./verify-silicon.sh
```

Common failures:

- `FileNotFoundError: [Errno 2] No such file or directory: 'clang'` → install clang and put it on `PATH`; tinygrad compiles every CPU kernel with it.
- `FileNotFoundError: dxcc is required on PATH` (or `dxcc-sim`, `dx_open_rt`, `xylo-dx-chain`) → add `~/.local/bin` to `PATH`. For the device chain, see [Freeze a DX-M1 chain](../README.md#freeze-a-dx-m1-chain).
- `FileNotFoundError: missing NPU character device /dev/dxrt0` → unset `DXM1_BACKEND_MODE` to use the simulator.
- `RuntimeError: cannot confirm /dev/dxrt0 is idle` → use `fuser -v /dev/dxrt0` to look for other processes or check the error from `fuser`.
- `RuntimeError: corrupt cached artifact` → delete the named hash directory under `XYLO_CACHE_DIR`.
- `error: cannot create the lock file ... because --locked was passed to prevent this` → for a source build of `xylo-dx-chain`, use the corresponding release checkout with its `Cargo.lock`.

Outputs:

- `venv/` in the clone contains tinygrad 0.15.0 and this package. `ops_dxm1.py` lands in `venv/lib/python3.15/site-packages/tinygrad/runtime/`, and `xylo-run` lands in `venv/bin/`.
- `~/.local/bin/` contains `dxcc`, `dxcc-sim` and the `dx_open_*` runtime tools. The optional device chain instructions install `xylo-dx-chain` there too.
- Compiled NPU graphs, which contain the quantized weights, go in `XYLO_CACHE_DIR`, one directory per content hash. The default is `$XDG_CACHE_HOME/tinygrad-xylo` or `~/.cache/tinygrad-xylo`. The smoke test uses `$smoke_cache`, and the tests use temporary directories.
- tinygrad's kernel cache: `CACHEDB`, default `$XDG_CACHE_HOME/tinygrad/cache.db`, or `~/.cache/tinygrad/cache.db` on Linux.

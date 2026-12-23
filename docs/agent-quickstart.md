# Set up tinygrad-xyloNPU with a coding agent

```sh
claude "Set up https://github.com/XylolabsInc/tinygrad-xyloNPU by following its docs/agent-quickstart.md"
```

Start it in an empty folder. Codex and other coding agents take the same text.

## For the agent

- Ask the user before you use sudo, install or load a driver, or open a card.
- Read [README.md](../README.md) and [AGENTS.md](../AGENTS.md) first. The steps below clone the repository themselves; git may warn that the release tag "is not a commit", which is harmless.
- Run the prerequisite checks. If something is missing, tell the user and ask before you install it. If not, carry on without asking. Skip everything marked "needs the device" unless the user wants to use a card.
- Follow [Steps](#steps) with the release they name, as far as the smoke test. Building the NPU tools takes a while and about 5 GB. Stop there; the rest of the page is for later requests. The last output line should be:

  ```text
  {'compiles': 1, 'linear': 1, 'sim': 1} True
  ```

- Show the user the real output, say whether it matches, and list what you installed and where.

## What to ask for next

- "Run my tinygrad script with DEVICE=ARIES and show me how many layers went to the NPU simulator."
- "Freeze a stack of Linear layers into one DX-M1 chain and compare it with the CPU result."

The default mode uses the host simulators. Device mode needs an idle MLA100 or DX-M1 and a root shell for the full check.

## Steps

Last run on Linux x86_64 with Python 3.14.0, clang 23.1.7, Rust 1.100.1 and uv 0.9.8. The default `sim` mode runs every compiled graph in the host simulators, so no NPU is needed.

```sh
uname -sm                # Linux x86_64; device mode needs Linux
git --version            # any git
uv --version             # uv 0.9.8 in the last run
uv python find 3.14      # a CPython 3.14 path (requires-python >=3.14); uv venv downloads one if missing
clang --version          # any clang; tinygrad 0.14.0 compiles its CPU kernels with it
rustc --version          # rustc 1.100 or newer (dx-open-runtime sets rust-version 1.100)
df -Pk "${TMPDIR:-/tmp}" | awk 'NR==2 {print ($4 >= 8388608) ? "disk-ok" : "need 8 GiB"}'   # disk-ok
ls -l /dev/aries0 /dev/dxrt0   # needs the device: two character devices (crw-...)
```

Install from the `v0.1.0` tag. `pyproject.toml` pins `tinygrad==0.14.0`. The NPU tools build at release tags with each repo's `Cargo.lock` (`--locked`).

```sh
git clone --branch v0.1.0 --depth 1 https://github.com/XylolabsInc/tinygrad-xyloNPU.git && cd tinygrad-xyloNPU
uv venv --python 3.14 venv && . venv/bin/activate
uv pip install '.[test]'

tools=$(mktemp -d "${TMPDIR:-/tmp}/xylo-tools.XXXXXX")
for pin in aries-open-compiler@v0.3.0 aries-open-runtime@v0.3.1 dx-open-compiler@v0.3.1 dx-open-runtime@v0.6.0; do
  repo=${pin%@*}
  git clone -q --filter=blob:none "https://github.com/XylolabsInc/$repo.git" "$tools/$repo"
  git -C "$tools/$repo" -c advice.detachedHead=false checkout -q "${pin#*@}"
done
cargo build --locked --target-dir "$tools/target" --manifest-path "$tools/aries-open-compiler/Cargo.toml" --bin mxcc
cargo build --locked --target-dir "$tools/target" --manifest-path "$tools/aries-open-runtime/Cargo.toml" --bin aries-rt
cargo build --locked --target-dir "$tools/target" --manifest-path "$tools/dx-open-compiler/Cargo.toml" --bin dxcc --bin dxcc-sim
(cd "$tools/dx-open-runtime" && cargo build --locked --target-dir "$tools/target" --manifest-path runtime/Cargo.toml --bin dx_open_rt)   # reads the AVX2 setting from its .cargo/config.toml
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
- `error: cannot create the lock file ... because --locked was passed to prevent this` → the clone is at a commit without a `Cargo.lock`; rerun the `git checkout` line for the pinned tag.

Outputs:

- `venv/` in the clone: tinygrad 0.14.0 and this package. `ops_aries.py` and `ops_dxm1.py` land in `venv/lib/python3.14/site-packages/tinygrad/runtime/`, and `xylo-run` and `xylo-dx-chain` in `venv/bin/`.
- `$tools/target/debug/`: `mxcc`, `aries-rt`, `dxcc`, `dxcc-sim` and `dx_open_rt`. The debug build tree takes about 5 GB. Crate downloads go to `$CARGO_HOME` (default `~/.cargo`).
- Compiled NPU graphs, which contain the quantized weights: `XYLO_CACHE_DIR`, default `$XDG_CACHE_HOME/tinygrad-xylo` or `~/.cache/tinygrad-xylo`, one directory per content hash. The tests use a pytest temporary directory instead.
- tinygrad's kernel cache: `CACHEDB`, default `$XDG_CACHE_HOME/tinygrad/cache.db`, or `~/.cache/tinygrad/cache.db` on Linux.

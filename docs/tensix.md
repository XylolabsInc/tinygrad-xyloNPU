<!-- Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Tenstorrent Blackhole

On Linux x86-64 with clang and uv, install this package from the checkout.

```sh
uv venv --python 3.15 /tmp/tinygrad-tensix
. /tmp/tinygrad-tensix/bin/activate
uv pip install '.[test]'
```

In a separate Python 3.12 environment, install [TT-NN 0.85.0](https://pypi.org/project/ttnn/0.85.0/), its matching [SFPI compiler](https://github.com/tenstorrent/sfpi/releases), and CPU PyTorch. Set `TENSIX_PYTHON` to that environment's interpreter. For simulator mode, set `TT_METAL_SIMULATOR` to the [Blackhole ttsim 1.20.0](https://github.com/tenstorrent/ttsim/releases/tag/v1.20.0) library.

```sh
export TENSIX_PYTHON=/path/to/ttnn-venv/bin/python
export TT_METAL_SIMULATOR=/path/to/libttsim_bh.so
DEVICE=TENSIX xylo-run model.py
DEV=CPU python -m pytest -q -s tests/verify_tensix.py
```

Use the [README example](../README.md#example-model) as `model.py`. In Python, build and realize tensors inside `with use("TENSIX"):` from `tinygrad_xylo_npu`. Each matched graph runs one TT-NN projection. The CPU packs Conv2d input patches and runs the other tinygrad kernels.

For device mode, install the [Tenstorrent driver and firmware](https://github.com/tenstorrent/tt-metal/blob/v0.85.0/INSTALLING.md). Set `TT_MESH_GRAPH_DESC_PATH` to the SDK's single-chip Blackhole mesh descriptor and `TT_VISIBLE_DEVICES` to the index of an idle chip.

```sh
unset TT_METAL_SIMULATOR
export TT_MESH_GRAPH_DESC_PATH=/path/to/p150_mesh_graph_descriptor.textproto
export TENSIX_BACKEND_MODE=device TT_VISIBLE_DEVICES=0
DEV=CPU python -m pytest -q -s tests/verify_tensix.py
```

The tests compare outputs with tinygrad CPU FP32 and check TT-NN's graph for a single device matmul.

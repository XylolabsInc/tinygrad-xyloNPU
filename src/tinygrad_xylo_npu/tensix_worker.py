# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Run TT-NN in the SDK's Python environment."""

import json
import socket
import sys
from contextlib import ExitStack


def serve(channel, reader, cleanup):
    import numpy as np
    import torch
    import ttnn

    device = ttnn.open_device(device_id=0)
    cleanup.callback(ttnn.close_device, device)
    if device.arch().name != "BLACKHOLE" or device.get_num_devices() != 1:
        raise RuntimeError("TENSIX requires one Blackhole chip")
    device.enable_program_cache()
    grid = device.compute_with_storage_grid_size()
    core_grid = ttnn.CoreGrid(x=grid.x, y=grid.y)
    config = ttnn.init_device_compute_kernel_config(
        device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False, fp32_dest_acc_en=True,
    )

    def read_tensor(rows, cols):
        data = np.empty((rows, cols), dtype="<f4")
        if reader.readinto(data) != data.nbytes:
            raise EOFError("incomplete TT-NN projection input")
        return torch.from_numpy(data)

    def upload(tensor):
        return ttnn.from_torch(tensor, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)

    channel.sendall(b"null\n")
    while header := reader.readline():
        m, k, n, has_bias, relu = json.loads(header)
        # Read the whole request before invoking the SDK so upload errors reach the sender.
        host_x, host_w = read_tensor(m, k), read_tensor(k, n)
        host_bias = read_tensor(1, n) if has_bias else None
        x, w = upload(host_x), upload(host_w)
        bias = upload(host_bias) if host_bias is not None else None
        # The explicit core grid lets TT-NN fuse the bias and activation.
        y = ttnn.linear(
            x, w, bias=bias, activation="relu" if relu else None,
            core_grid=core_grid, compute_kernel_config=config, dtype=ttnn.float32,
        )
        if not ttnn.is_tensor_storage_on_device(y) or y.dtype != ttnn.float32:
            raise RuntimeError("TT-NN projection did not return a device FP32 tensor")
        result = np.ascontiguousarray(ttnn.to_torch(y).numpy(), dtype="<f4")
        if result.shape != (m, n):
            raise RuntimeError(f"unexpected TT-NN output shape {result.shape}")
        del host_x, host_w, host_bias, x, w, bias, y
        channel.sendall(b"null\n")
        channel.sendall(result)


if __name__ == "__main__":
    # Use a separate channel so native SDK logs cannot corrupt tensor data.
    with socket.socket(fileno=int(sys.argv[1])) as channel, channel.makefile("rb") as reader, ExitStack() as cleanup:
        try:
            serve(channel, reader, cleanup)
        except Exception as exc:
            try:
                channel.sendall(json.dumps(f"{type(exc).__name__}: {exc}").encode() + b"\n")
            except OSError:
                pass
            raise

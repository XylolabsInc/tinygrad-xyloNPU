# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""TENSIX graph and fallback checks against tinygrad CPU FP32."""

import json
import os
import shlex
from textwrap import dedent

import numpy as np
import pytest
from tinygrad import Device, Tensor, TinyJit, dtypes, nn

from tinygrad_xylo_npu import use
from tinygrad_xylo_npu.tensix import TensixWorker


def run(device, model):
    rng = np.random.default_rng(1701)

    def draw(*shape, scale=1):
        return Tensor((rng.standard_normal(shape) * scale).astype(np.float32)).realize()

    with use(device):
        y = model(draw).realize()
        assert y.device == device and y.dtype == dtypes.float32
        return y.numpy()


@pytest.fixture
def tensix():
    device = Device["TENSIX"]
    device.counts.clear()
    return device


def compare(dev, model, *, linear=0, conv=0, relu=0):
    ref = run("CPU", model)
    got = run("TENSIX", model)
    assert got.shape == ref.shape
    assert dev.counts["linear"] == linear and dev.counts["conv"] == conv
    assert dev.counts["relu"] == relu and dev.counts[dev.mode] == linear + conv
    if linear or conv:
        delta = got.astype(np.float64) - ref
        relative_l2 = np.linalg.norm(delta) / np.linalg.norm(ref)
        max_abs = np.max(np.abs(delta))
        print(f"TENSIX {dev.mode} {got.shape} relative_l2={relative_l2:.6f} max_abs={max_abs:.6f}")
        assert relative_l2 <= 0.01
        assert max_abs <= 0.02 * np.max(np.abs(ref))
    else:
        assert dev.counts["fallback"] > 0
        np.testing.assert_array_equal(got, ref)


@pytest.mark.parametrize("lhs,rhs", [
    ((1, 64), (64, 64)), ((3, 7), (7, 11)), ((2, 65), (65, 70)),
    ((5, 32), (32, 17)), ((7,), (7, 11)), ((3, 7), (7,)),
])
def test_matmul(tensix, lhs, rhs):
    compare(tensix, lambda draw: draw(*lhs) @ draw(*rhs, scale=lhs[-1]**-0.5), linear=1)


@pytest.mark.parametrize("bias,relu", [(False, False), (True, False), (False, True), (True, True)])
def test_linear(tensix, bias, relu):
    def model(draw):
        layer = nn.Linear(29, 37, bias=bias)
        layer.weight = draw(37, 29, scale=29**-0.5)
        if bias:
            layer.bias = draw(37, scale=0.1)
        y = layer(draw(4, 29))
        return y.relu() if relu else y

    compare(tensix, model, linear=1, relu=int(relu))


@pytest.mark.parametrize("kernel,pad,bias,relu", [
    (1, 0, True, False), (3, 0, False, False), (3, 1, True, True),
])
def test_conv2d(tensix, kernel, pad, bias, relu):
    def model(draw):
        layer = nn.Conv2d(3, 8, kernel, padding=pad, bias=bias)
        layer.weight = draw(8, 3, kernel, kernel, scale=0.1)
        if bias:
            layer.bias = draw(8, scale=0.1)
        y = layer(draw(1, 3, 8, 9))
        return y.relu() if relu else y

    compare(tensix, model, conv=1, relu=int(relu))


def test_tinyjit_mixed_graph(tensix):
    def model(draw):
        w1, w2, bias = draw(11, 17, scale=0.2), draw(17, 13, scale=0.2), draw(17, scale=0.1)

        @TinyJit
        def block(x):
            y = (x @ w1 + bias).relu().realize()
            return (y @ w2).realize().silu()

        for _ in range(3):
            y = block(draw(5, 11))
        return y

    compare(tensix, model, linear=6, relu=3)
    assert tensix.counts["fallback"] > 0


def test_exact_fallback(tensix):
    compare(tensix, lambda draw: draw(3, 7).silu().softmax(axis=-1))


def test_strided_fallback(tensix):
    compare(tensix, lambda draw: draw(1, 3, 7, 7).conv2d(draw(4, 3, 3, 3), stride=2))


def test_scalar_dot_fallback(tensix):
    compare(tensix, lambda draw: draw(7) @ draw(7))


def test_nonfinite_fallback(tensix):
    x = np.eye(7, dtype="f")
    x[0, 0] = np.nan
    compare(tensix, lambda draw: Tensor(x) @ Tensor(np.eye(7, dtype="f")))


def test_tt_graphs(tensix, monkeypatch, tmp_path):
    # Capture inside the SDK interpreter while keeping the production dispatch path.
    trace = tmp_path / "trace.jsonl"
    fail_next = tmp_path / "fail-next"
    audit = tmp_path / "audit.py"
    audit.write_text(dedent(f"""\
        import json
        import runpy
        import sys
        from pathlib import Path

        import ttnn

        fail_next = Path({str(fail_next)!r})
        from_torch = ttnn.from_torch
        linear = ttnn.linear

        def upload(*args, **kwargs):
            if fail_next.exists():
                fail_next.unlink()
                raise RuntimeError("injected TT-NN upload failure")
            return from_torch(*args, **kwargs)

        def capture(*args, **kwargs):
            ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
            try:
                return linear(*args, **kwargs)
            finally:
                graph = ttnn.graph.end_graph_capture()
                with open({str(trace)!r}, "a") as out:
                    print(json.dumps(ttnn.graph.extract_calltrace(graph)), file=out)

        ttnn.from_torch = upload
        ttnn.linear = capture
        del sys.argv[:2]
        runpy.run_path(sys.argv[0], run_name="__main__")
        """))
    launcher = tmp_path / "python"
    python = os.environ["TENSIX_PYTHON"]
    launcher.write_text(f'#!/bin/sh\nexec {shlex.quote(python)} -I {shlex.quote(str(audit))} "$@"\n')
    launcher.chmod(0o700)
    tensix.finalize()
    monkeypatch.setenv("TENSIX_PYTHON", str(launcher))

    def matmul(draw):
        return draw(5, 32) @ draw(32, 17)

    try:
        for model, counts in (
            (matmul, {"linear": 1}),
            (lambda draw: (draw(4, 29) @ draw(29, 37) + draw(37)).relu(), {"linear": 1, "relu": 1}),
            (lambda draw: draw(1, 3, 8, 9).conv2d(draw(8, 3, 3, 3), draw(8), padding=1).relu(),
             {"conv": 1, "relu": 1}),
        ):
            tensix.counts.clear()
            compare(tensix, model, **counts)
        dispatches = [
            [name for name in json.loads(line) if "DeviceOperation" in name]
            for line in trace.read_text().splitlines()
        ]
        assert len(dispatches) == 3
        assert all(len(ops) == 1 and "MatmulDeviceOperation" in ops[0] for ops in dispatches), dispatches

        tensix.counts.clear()
        fail_next.touch()
        with pytest.raises(RuntimeError, match="TT-NN worker: RuntimeError: injected TT-NN upload failure"):
            run("TENSIX", matmul)
        assert tensix.worker is None
        assert tensix.counts[tensix.mode] == tensix.counts["fallback"] == 0
        compare(tensix, matmul, linear=1)
    finally:
        tensix.finalize()


def test_device_selection_rejects_multiple_chips(monkeypatch):
    monkeypatch.delenv("TT_METAL_SIMULATOR", raising=False)
    monkeypatch.setenv("TT_VISIBLE_DEVICES", "0,1")
    with pytest.raises(RuntimeError, match="TT_VISIBLE_DEVICES"):
        TensixWorker("device")


def test_worker_start_failure_then_retry(tensix, monkeypatch, tmp_path):
    tensix.finalize()
    model = lambda draw: draw(3, 7) @ draw(7, 11)
    with monkeypatch.context() as env:
        env.setenv("TENSIX_PYTHON", str(tmp_path / "missing"))
        with pytest.raises(RuntimeError, match="cannot start TT-NN worker"):
            run("TENSIX", model)
    assert tensix.worker is None
    assert tensix.counts["linear"] == tensix.counts[tensix.mode] == 0
    compare(tensix, model, linear=1)

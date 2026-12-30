# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Compare QNN projections and tinygrad's CPU FP32 results."""

import json
import os
import platform
from pathlib import Path

import numpy as np
import pytest
from tinygrad import Tensor, TinyJit, Variable, dtypes, nn

from tinygrad_xylo_npu import stats, use


def sample(shape, seed):
    return Tensor(np.random.default_rng(seed).uniform(-1, 1, shape).astype(np.float32)).realize()


def evaluate(build, device):
    with use(device):
        before = stats()
        out = build().realize()
        assert out.device == device and out.dtype == dtypes.float32
        values = out.numpy()
        after = stats()
    return values, {key: count - before.get(key, 0) for key, count in after.items()}


@pytest.fixture
def compare():
    if not os.getenv("QCS6490_QNN_BACKEND"):
        pytest.skip("set QCS6490_QNN_BACKEND to run the QNN graph checks")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxruntime_qnn")

    def check(build, *, kind="linear", launches=1, relu=0, fallback=False):
        ref, _ = evaluate(build, "CPU")
        got, counts = evaluate(build, "QCS6490")
        assert got.shape == ref.shape and got.dtype == ref.dtype == np.float32
        assert counts.get(kind, 0) == counts.get("qnn", 0) == launches
        assert counts.get("linear", 0) + counts.get("conv", 0) == launches
        assert counts.get("relu", 0) == relu
        if fallback:
            assert counts.get("fallback", 0) > 0
        np.testing.assert_allclose(got, ref, rtol=0.03, atol=0.02 * np.max(np.abs(ref)))
        a, b = got.astype(np.float64).ravel(), ref.astype(np.float64).ravel()
        cosine = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)) if np.any(b) else 1.0
        assert cosine >= 0.999
        target = "board" if platform.machine() in ("aarch64", "arm64") else "host"
        print(f"QCS6490 DragonWing {target} {kind} {got.shape} graphs={launches} cos={cosine:.6f}")

    return check


@pytest.mark.parametrize(
    "x,w",
    [
        ((1, 64), (64, 64)),
        ((3, 7), (7, 11)),
        ((2, 65), (65, 70)),
        ((5, 32), (32, 17)),
        ((7,), (7, 11)),
        ((3, 7), (7,)),
    ],
)
def test_matmul(compare, x, w):
    compare(lambda: sample(x, 1) @ sample(w, 2))


def test_wide_reduction(compare):
    def build():
        x = Tensor(np.ones((3, 1024), dtype=np.float32)).realize()
        w = Tensor(np.ones((1024, 5), dtype=np.float32)).realize()
        return x @ w

    compare(build)


@pytest.mark.parametrize("bias,relu", [(False, False), (True, False), (True, True)])
def test_linear(compare, bias, relu):
    def build():
        layer = nn.Linear(29, 37, bias=bias)
        layer.weight = sample((37, 29), 3)
        if bias:
            layer.bias = sample((37,), 4)
        y = layer(sample((4, 29), 5))
        return y.relu() if relu else y

    compare(build, relu=int(relu))


@pytest.mark.parametrize("bias,relu", [(0.0, False), (1e-7, False), (1e-7, True)])
def test_zero_activation(compare, bias, relu):
    def build():
        x = Tensor(np.zeros((3, 17), dtype=np.float32)).realize()
        b = Tensor(np.linspace(-bias, bias, 21, dtype=np.float32)).realize()
        y = x @ sample((17, 21), 26) + b
        return y.relu() if relu else y

    compare(build, relu=int(relu))


def test_small_activation(compare):
    def build():
        x = (sample((3, 17), 27) * 1e-18).realize()
        b = (sample((21,), 28) * 1e-18).realize()
        return x @ sample((17, 21), 29) + b

    compare(build)


@pytest.mark.parametrize("kernel,pad,bias,relu", [(1, 0, True, True), (3, 0, False, False), (3, 1, True, True)])
def test_conv(compare, kernel, pad, bias, relu):
    def build():
        layer = nn.Conv2d(3, 8, kernel, padding=pad, bias=bias)
        layer.weight = sample((8, 3, kernel, kernel), 6)
        if bias:
            layer.bias = sample((8,), 7)
        y = layer(sample((1, 3, 8, 9), 8))
        return y.relu() if relu else y

    compare(build, kind="conv", relu=int(relu))


def test_tinyjit_mixed(compare):
    def build():
        w1, w2 = sample((11, 17), 9), sample((17, 13), 10)

        @TinyJit
        def model(x):
            return (x @ w1).relu().realize().silu().realize() @ w2

        model(sample((5, 11), 11))
        model(sample((5, 11), 12))
        return model(sample((5, 11), 13))

    compare(build, launches=6, relu=3, fallback=True)


def test_changed_bias(compare):
    def build():
        x, w, b = sample((3, 13), 14), sample((13, 17), 15), sample((17,), 16)
        y = (x @ w + b).realize()
        z = (x @ w + (b + 1).realize()).realize()
        return z - y

    compare(build, launches=2, fallback=True)


def test_cache(compare):
    def build():
        x, w = sample((3, 19), 17), sample((19, 21), 18)
        y = (x @ w).realize()
        copied_x = Tensor(x.numpy()).realize()
        before = stats().get("memory_hits", 0)
        z = (copied_x @ w).realize()
        if x.device == "QCS6490":
            assert stats()["memory_hits"] == before + 1
        return (y + z) * 0.5

    compare(build, launches=2)


def test_htp_execution(compare, monkeypatch, tmp_path):
    import onnxruntime as ort

    inference_session = ort.InferenceSession
    sessions = []

    def profile_session(model, options, **kwargs):
        options.enable_profiling = True
        options.profile_file_prefix = str(tmp_path / "htp")
        session = inference_session(model, options, **kwargs)
        sessions.append(session)
        return session

    monkeypatch.setattr(ort, "InferenceSession", profile_session)
    compare(lambda: sample((2, 11), 30) @ sample((11, 13), 31))
    (session,) = sessions
    events = json.loads(Path(session.end_profiling()).read_text())
    (node,) = [event["args"] for event in events if event["cat"] == "Node"]
    assert node["provider"] == "QNNExecutionProvider"
    assert any(
        args.get("qnn_operation") == "execute"
        and args.get("qnn_event_type") == "EXECUTE"
        and args.get("qnn_timing_source") == "BACKEND"
        for args in (event.get("args", {}) for event in events)
    )


def check_backend_failure(error, message):
    with use("QCS6490"):
        x, w = sample((2, 7), 23), sample((7, 9), 24)
        before = stats()
        with pytest.raises(error, match=message):
            (x @ w).realize()
        assert stats() == before


def test_missing_htp_backend(monkeypatch, tmp_path):
    monkeypatch.delenv("QCS6490_QNN_BACKEND", raising=False)
    check_backend_failure(RuntimeError, "set QCS6490_QNN_BACKEND")
    monkeypatch.setenv("QCS6490_QNN_BACKEND", str(tmp_path / "libQnnCpu.so"))
    check_backend_failure(ValueError, "must point to libQnnHtp")
    monkeypatch.setenv("QCS6490_QNN_BACKEND", str(tmp_path / "libQnnHtp.so"))
    check_backend_failure(FileNotFoundError, "missing QCS6490 HTP library")


def test_unloadable_htp_backend(monkeypatch, tmp_path):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxruntime_qnn")
    library = tmp_path / "libQnnHtp.so"
    library.touch()
    monkeypatch.setenv("QCS6490_QNN_BACKEND", str(library))
    check_backend_failure(RuntimeError, "could not create an HTP graph")


def strided_conv():
    return sample((1, 3, 7, 7), 19).conv2d(sample((4, 3, 3, 3), 20), stride=2)


def symbolic_reduce():
    rows = Variable("rows", 1, 8).bind(5)
    return (sample((8, 11), 21)[:rows] + 1).square().sum(axis=0)


def scalar_dot():
    return sample((7,), 1) @ sample((7,), 2)


def nonfinite_matmul():
    x = np.eye(7, dtype=np.float32)
    x[0, 0] = np.nan
    return Tensor(x) @ Tensor(np.eye(7, dtype=np.float32))


@pytest.mark.parametrize("build", [strided_conv, symbolic_reduce, scalar_dot, nonfinite_matmul])
def test_cpu_fallback(build, monkeypatch):
    monkeypatch.delenv("QCS6490_QNN_BACKEND", raising=False)
    ref, _ = evaluate(build, "CPU")
    got, counts = evaluate(build, "QCS6490")
    assert counts["fallback"] > 0 and counts.get("qnn", 0) == 0
    np.testing.assert_array_equal(got, ref)

# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Build and run one QNN graph per matched projection."""

import hashlib
import math
import os
from collections import OrderedDict
from pathlib import Path
from threading import Lock

import numpy as np
from onnx import TensorProto, helper, numpy_helper

_PROVIDER = "QNNExecutionProvider"
_ACT_ZERO = 32768
_WEIGHT_ZERO = 128
# Encode the graph in fixed units and apply the FP32 scales at the host boundary.
_X_UNIT = np.float32(1 / _ACT_ZERO)
_W_UNIT = np.float32(1 / _WEIGHT_ZERO)
_BIAS_UNIT = _X_UNIT * _W_UNIT


def quantize(x, scale, zero, dtype):
    info = np.iinfo(dtype)
    return np.clip(np.rint(x.astype(np.float64) / scale) + zero, info.min, info.max).astype(dtype)


def activation_scale(x):
    peak = float(np.max(np.abs(x)))
    return 2.0 ** math.ceil(math.log2(peak)) / (_ACT_ZERO - 1) if peak else 0.0


def projection_model(p, w, b, x_scale):
    x_shape = (1, p.k, p.height or 1, p.width or p.m)
    y_shape = (1, p.n, *(dim + 2 * p.pad - p.kernel + 1 for dim in x_shape[2:]))

    weight_peak = float(np.max(np.abs(w)))
    bias_peak = float(np.max(np.abs(b)))
    w_shape = (p.n, p.k, p.kernel, p.kernel)
    if x_scale and weight_peak:
        # Keep the bias within int32 even when the product has a small scale.
        b_scale = max(x_scale * (weight_peak / (_WEIGHT_ZERO - 1)), bias_peak / 2**30)
        w_q = quantize(w.reshape(w_shape), b_scale / x_scale, _WEIGHT_ZERO, np.uint8)
    else:
        # The output depends only on bias. Give it the full output range.
        b_scale = (bias_peak or 1.0) / (_ACT_ZERO - 1)
        w_q = np.full(w_shape, _WEIGHT_ZERO, dtype=np.uint8)
    b_q = quantize(b, b_scale, 0, np.int32)

    # Bound the accumulator in integer units before requantizing the output.
    w_sum = np.abs(w_q.astype(np.int16) - _WEIGHT_ZERO).reshape(p.n, -1).sum(axis=1)
    bound = int((w_sum * _ACT_ZERO + np.abs(b_q)).max())
    # A zero output offset clamps negative values for the fused ReLU.
    y_zero = 0 if p.relu else _ACT_ZERO
    y_factor = bound / (np.iinfo(np.uint16).max - y_zero) if bound else 1.0
    y_unit = np.float32(_BIAS_UNIT * y_factor)

    params = {
        "x_scale": _X_UNIT, "x_zero": np.uint16(_ACT_ZERO),
        "w_q": w_q, "w_scale": _W_UNIT, "w_zero": np.uint8(_WEIGHT_ZERO),
        "b_q": b_q, "b_scale": _BIAS_UNIT, "b_zero": np.int32(0),
        "y_scale": y_unit, "y_zero": np.uint16(y_zero),
    }
    nodes = [
        helper.make_node("DequantizeLinear", [f"{name}_q", f"{name}_scale", f"{name}_zero"], [name])
        for name in ("x", "w", "b")
    ]
    nodes += [
        helper.make_node("Conv", ["x", "w", "b"], ["y"], name="projection", pads=[p.pad] * 4),
        helper.make_node("QuantizeLinear", ["y", "y_scale", "y_zero"], ["y_q"]),
    ]
    graph = helper.make_graph(
        nodes, "projection",
        [helper.make_tensor_value_info("x_q", TensorProto.UINT16, x_shape)],
        [helper.make_tensor_value_info("y_q", TensorProto.UINT16, y_shape)],
        [numpy_helper.from_array(np.asarray(value), name) for name, value in params.items()],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)], ir_version=10)
    return model.SerializeToString(), y_shape, float(y_unit) / float(_BIAS_UNIT) * b_scale, y_zero


def qnn_session(model, backend):
    try:
        import onnxruntime as ort
        import onnxruntime_qnn as oq
    except ImportError as exc:
        raise RuntimeError("install tinygrad-xylo-npu with the qcs6490 extra") from exc

    devices = [dev for dev in ort.get_ep_devices() if dev.ep_name == _PROVIDER]
    if not devices:
        ort.register_execution_provider_library(_PROVIDER, oq.get_library_path())
        devices = [dev for dev in ort.get_ep_devices() if dev.ep_name == _PROVIDER]
    if not devices:
        raise RuntimeError("QNN execution provider has no available device")
    devices = [dev for dev in devices if dev.device.type == ort.OrtHardwareDeviceType.NPU] or devices
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    options.add_session_config_entry("session.record_ep_graph_assignment_info", "1")
    options.add_provider_for_devices(devices, {"backend_path": str(backend), "htp_arch": "68"})
    session = ort.InferenceSession(model, options, enable_fallback=False)
    partitions = session.get_provider_graph_assignment_info()
    if len(partitions) != 1 or partitions[0].ep_name != _PROVIDER:
        raise RuntimeError("expected one QNN graph for the projection")
    return session


class QNN:
    def __init__(self, counts):
        self.counts = counts
        self.sessions = OrderedDict()
        self.lock = Lock()

    def bind(self, p, w, b, x_scale):
        path = os.getenv("QCS6490_QNN_BACKEND")
        if not path:
            raise RuntimeError("set QCS6490_QNN_BACKEND to the installed libQnnHtp.so")
        backend = Path(path).absolute()
        if backend.name != "libQnnHtp.so":
            raise ValueError("QCS6490_QNN_BACKEND must point to libQnnHtp.so")
        if not backend.is_file():
            raise FileNotFoundError(f"missing QCS6490 HTP library: {backend}")
        key = (backend, p, x_scale, hashlib.sha256(np.ascontiguousarray(w)).digest(), hashlib.sha256(b).digest())
        if key in self.sessions:
            self.sessions.move_to_end(key)
            self.counts["memory_hits"] += 1
            return self.sessions[key]

        model, y_shape, y_scale, y_zero = projection_model(p, w, b, x_scale)
        try:
            session = qnn_session(model, backend)
        except Exception as exc:
            raise RuntimeError(f"QCS6490 could not create an HTP graph with {backend}: {exc}") from exc
        entry = self.sessions[key] = (session, y_shape, y_scale, y_zero)
        self.counts["compiles"] += 1
        if len(self.sessions) > 16:
            self.sessions.popitem(last=False)
        return entry

    def run(self, p, x, w, b):
        x_scale = activation_scale(x)
        x = x.reshape(1, p.k, p.height, p.width) if p.height else x.reshape(p.m, p.k).T[None, :, None, :]
        x_q = quantize(x, x_scale or 1.0, _ACT_ZERO, np.uint16)
        with self.lock:
            session, y_shape, y_scale, y_zero = self.bind(p, w, b, x_scale)
            try:
                (y_q,) = session.run(["y_q"], {"x_q": np.ascontiguousarray(x_q)})
            except Exception as exc:
                raise RuntimeError(f"QCS6490 HTP graph execution failed: {exc}") from exc
        if y_q.dtype != np.uint16 or y_q.shape != y_shape:
            raise RuntimeError(f"QCS6490 HTP returned {y_q.dtype} {y_q.shape}, expected uint16 {y_shape}")
        y = ((y_q.astype(np.float64) - y_zero) * y_scale).astype(np.float32)
        return y if p.height else y[0, :, 0].T

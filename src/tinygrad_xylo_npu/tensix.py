# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Tensix device and its synchronous TT-NN worker connection."""

import json
import os
import platform
import socket
import subprocess
from collections import Counter
from contextlib import suppress
from pathlib import Path
from threading import Lock

import numpy as np
from tinygrad.device import Compiled, HostAllocator

from .backend import NPUCompiler, NPUProgram, NPURenderer


class TensixWorker:
    def __init__(self, mode):
        python = os.getenv("TENSIX_PYTHON")
        if not python:
            raise RuntimeError("set TENSIX_PYTHON to the Python executable in the TT-NN environment")
        env = os.environ.copy()
        simulator = env.get("TT_METAL_SIMULATOR")
        if mode == "sim":
            if not simulator or not Path(simulator).is_file():
                raise RuntimeError("set TT_METAL_SIMULATOR to the Blackhole ttsim library")
            env["TT_METAL_SIMULATOR"] = str(Path(simulator).resolve())
            env.pop("TT_VISIBLE_DEVICES", None)
            env.pop("TT_MESH_GRAPH_DESC_PATH", None)
            env.update(TT_METAL_SLOW_DISPATCH_MODE="1", TT_METAL_DISABLE_SFPLOADMACRO="1")
        else:
            if simulator:
                raise RuntimeError("unset TT_METAL_SIMULATOR for TENSIX_BACKEND_MODE=device")
            visible = env.get("TT_VISIBLE_DEVICES", "")
            if not (visible.isascii() and visible.isdecimal()):
                raise RuntimeError("set TT_VISIBLE_DEVICES to one Blackhole chip index")
            for name in ("TT_METAL_SIMULATOR", "TT_METAL_SLOW_DISPATCH_MODE", "TT_METAL_DISABLE_SFPLOADMACRO"):
                env.pop(name, None)

        self.channel, peer = socket.socketpair()
        try:
            with peer:
                fd = peer.fileno()
                self.process = subprocess.Popen(
                    [python, "-I", str(Path(__file__).with_name("tensix_worker.py")), str(fd)],
                    env=env,
                    pass_fds=(fd,),
                )
        except OSError as exc:
            self.channel.close()
            raise RuntimeError(f"cannot start TT-NN worker using TENSIX_PYTHON={python}") from exc
        except BaseException:
            self.channel.close()
            raise
        self.channel.settimeout(180)
        self.reader = self.channel.makefile("rb")
        try:
            self.read_status()
        except OSError as exc:
            self.close()
            raise RuntimeError("TT-NN worker startup failed") from exc
        except BaseException:
            self.close()
            raise

    def read_status(self):
        response = self.reader.readline()
        if not response:
            raise RuntimeError(f"TT-NN worker closed its connection (exit status {self.process.poll()})")
        if (error := json.loads(response)) is not None:
            raise RuntimeError(f"TT-NN worker: {error}")

    def project(self, x, w, bias, relu):
        self.channel.sendall(json.dumps([*x.shape, w.shape[1], bias is not None, relu]).encode() + b"\n")
        for array in (x, w, bias):
            if array is not None:
                self.channel.sendall(np.ascontiguousarray(array, dtype="<f4"))
        self.read_status()
        size = x.shape[0] * w.shape[1] * 4
        data = self.reader.read(size)
        if len(data) != size:
            raise RuntimeError("incomplete TT-NN projection output")
        return np.frombuffer(data, dtype="<f4").reshape(x.shape[0], w.shape[1])

    def close(self):
        with suppress(OSError):
            self.channel.shutdown(socket.SHUT_WR)
        self.reader.close()
        self.channel.close()
        try:
            self.process.wait(timeout=120)
        except subprocess.TimeoutExpired:
            self.process.terminate()  # SIGKILL can leave the chip hung
            self.process.wait()


class TensixRenderer(NPURenderer):
    compiler_type = NPUCompiler


class TensixProgram(NPUProgram):
    def execute(self, p, x, w, b):
        if p.height:
            # Each row is one output pixel, in channel/kernel order.
            image = x.reshape(p.k, p.height, p.width)
            if p.pad:
                image = np.pad(image, ((0, 0), (p.pad, p.pad), (p.pad, p.pad)))
            windows = np.lib.stride_tricks.sliding_window_view(image, (p.kernel, p.kernel), axis=(1, 2))
            x = windows.transpose(1, 2, 0, 3, 4)
        y = self.dev.project(
            x.reshape(p.m, -1), w.reshape(p.n, -1).T, b if p.bias is not None else None, p.relu
        )
        return y.T if p.height else y


class TensixDevice(Compiled):
    renderers = [TensixRenderer]
    remote = None

    def __init__(self, device):
        if ":" in device:
            raise ValueError("only device index 0 is supported")
        self.mode = os.getenv("TENSIX_BACKEND_MODE", "sim")
        if self.mode not in ("sim", "device"):
            raise ValueError("TENSIX_BACKEND_MODE must be sim or device")
        self.counts = Counter()
        self.worker = None
        self.owner = os.getpid()
        self.lock = Lock()
        machine = platform.machine().lower()
        arch = {"aarch64": "arm64", "amd64": "x86_64"}.get(machine, machine)
        super().__init__(device, HostAllocator(self), TensixProgram, arch=arch + ",native")

    def project(self, x, w, bias, relu):
        if self.owner != os.getpid():
            raise RuntimeError("start TENSIX in a fresh process after fork")
        with self.lock:
            if self.worker is None:
                self.worker = TensixWorker(self.mode)
            try:
                return self.worker.project(x, w, bias, relu)
            except OSError as exc:
                self.stop_worker()
                raise RuntimeError("TT-NN projection communication failed") from exc
            except BaseException:
                self.stop_worker()
                raise

    def stop_worker(self):
        worker, self.worker = self.worker, None
        if worker is not None:
            worker.close()

    def synchronize(self, timeout=None):
        # Each projection reads the completed output before returning.
        pass

    def finalize(self):
        if self.owner == os.getpid():
            with self.lock:
                self.stop_worker()

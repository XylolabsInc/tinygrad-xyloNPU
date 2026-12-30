# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Stock tinygrad device ABI for QCS6490."""

import json
import platform
from collections import Counter
from dataclasses import asdict

from tinygrad.device import Compiled, HostAllocator
from tinygrad.renderer.cstyle import ClangRenderer

from .backend import NPUCompiler, NPUProgram
from .match import match
from .qcs6490_qnn import QNN


class QCS6490Renderer(ClangRenderer):
    supports_float4 = False

    def __init__(self, target):
        super().__init__(target)
        self.compiler = NPUCompiler(target)

    def render(self, uops):
        plan = match(uops)
        return json.dumps(asdict(plan) if plan else None) + "\n" + super().render(uops)


class QCS6490Program(NPUProgram):
    def execute(self, p, x, w, b):
        return self.dev.qnn.run(p, x, w, b)


class QCS6490Device(Compiled):
    renderers = [QCS6490Renderer]
    remote = None
    mode = "qnn"

    def __init__(self, device):
        if ":" in device:
            raise ValueError("only device index 0 is supported")
        self.counts = Counter()
        self.qnn = QNN(self.counts)
        machine = platform.machine().lower()
        arch = {"aarch64": "arm64", "amd64": "x86_64"}.get(machine, machine)
        super().__init__(device, HostAllocator(self), QCS6490Program, arch=arch + ",native")

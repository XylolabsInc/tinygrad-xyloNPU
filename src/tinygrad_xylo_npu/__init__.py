# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Scoped device selection for tinygrad."""

import os

from tinygrad import Context, Device


def use(device=None):
    """Preserve scalar index expressions while tinygrad lowers the requested graph."""
    name = (device or os.getenv("DEVICE") or Device.DEFAULT).upper()
    if name not in ("DXM1", "TENSIX", "QCS6490", "CPU"):
        raise ValueError("expected DEVICE=DXM1, TENSIX, QCS6490 or CPU")
    return Context(DEV=name, NOOPT=1, BEAM=0)


def stats(device=None):
    """Snapshot of successful launches, fallback kernels and artifact lookups."""
    return dict(getattr(Device[device or Device.DEFAULT], "counts", {}))

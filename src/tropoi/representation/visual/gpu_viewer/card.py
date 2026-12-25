"""The memory of the graphics card as every program on it shares it, and the wait for a late frame.

``cp.cuda.runtime.memGetInfo`` counts only this process's own memory under Windows and WSL 2: beside
a program holding 1664 of 2048 MiB it still calls 1676 MiB free. The driver then lends out more than the card
has and moves allocations to and from the computer's memory, so nothing fails, but frames take
seconds. The driver's management library, NVML, counts every program. This module imports no CuPy.
"""
from __future__ import annotations

import ctypes
import platform
import time

#: The card is short of memory when less than this is free: what the engine's cache may take (Engine.MEMO_BYTES).
SHORT = 256 << 20
#: Longest the window waits for a frame before it draws its controls again, seconds.
PATIENCE = 0.25
#: A frame later than this is explained in the bottom line, and the explanation stays this many seconds.
LATE, STAYS = 1.0, 5.0
#: After this many seconds the bottom line advises opening the viewer again: a frame can stay unfinished for good.
LOST = 30.0


class _Memory(ctypes.Structure):
    _fields_ = [(k, ctypes.c_ulonglong) for k in ("total", "free", "used")]


class Card:
    """Memory of the card at ``bus_id`` (CuPy's ``Device().pci_bus_id``). Where NVML does not
    answer, ``memory`` is None and ``short`` False: the viewer then runs as if nothing were known."""

    def __init__(self, bus_id: str, load=ctypes.CDLL):
        self.lib, self.handle = None, ctypes.c_void_p()
        try:
            lib = load("nvml.dll" if platform.system() == "Windows" else "libnvidia-ml.so.1")
            if lib.nvmlInit_v2() == 0 and lib.nvmlDeviceGetHandleByPciBusId_v2(
                    bus_id.encode(), ctypes.byref(self.handle)) == 0:
                self.lib = lib
        except (OSError, AttributeError):          # no library, or one without these calls
            pass

    def memory(self):
        """(used, total) bytes, every program's; None when unknown."""
        m = _Memory()
        if self.lib is None or self.lib.nvmlDeviceGetMemoryInfo(self.handle, ctypes.byref(m)) != 0:
            return None
        return m.used, m.total

    def short(self) -> bool:
        m = self.memory()
        return m is not None and m[1] - m[0] < SHORT


def wait(done, patience=PATIENCE, clock=time.perf_counter) -> bool:
    """Wait until ``done()``, at most ``patience`` seconds; whether it is."""
    end = clock() + patience
    while not done():
        if clock() >= end:
            return False
        time.sleep(0)
    return True


def notice(seconds, card, waiting=True) -> str:
    """The bottom line about a frame ``seconds`` late, still awaited or shown at last. Memory is named
    as the reason only when the card is short of it."""
    text = f"waiting for the GPU for {seconds:.0f} s" if waiting else f"the last frame took {seconds:.1f} s"
    if waiting and seconds >= LOST:
        return f"{text}; it may not come back: close the viewer and open it again"
    m = card.memory()
    if m is None or m[1] - m[0] >= SHORT:
        return text
    return (f"{text}: its memory is full ({m[0] / 2**20:.0f} of {m[1] / 2**20:.0f} MiB, all programs); "
            "closing others that use the GPU helps")


__all__ = ["Card", "wait", "notice", "SHORT", "PATIENCE", "LATE", "STAYS", "LOST"]

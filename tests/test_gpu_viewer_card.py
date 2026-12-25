"""The card's memory as every program shares it, and what is said of a late frame, without a GPU or CuPy."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from tropoi.representation.visual.gpu_viewer import card

MIB = 1 << 20


class Library:
    """NVML with one card at 0000:01:00.0 holding ``used`` of 2048 MiB; ``fails`` names a call that errors."""

    def __init__(self, used, fails=""):
        self.used, self.fails = used, fails

    def _code(self, name):
        return 1 if name == self.fails else 0

    def nvmlInit_v2(self):
        return self._code("init")

    def nvmlDeviceGetHandleByPciBusId_v2(self, bus_id, handle):
        return self._code("handle") if bus_id == b"0000:01:00.0" else 6

    def nvmlDeviceGetMemoryInfo(self, handle, m):
        m._obj.total, m._obj.used, m._obj.free = 2048 * MIB, self.used * MIB, (2048 - self.used) * MIB
        return self._code("memory")


def at(used, fails="", bus="0000:01:00.0"):
    return card.Card(bus, load=lambda name: Library(used, fails))


def test_memory_counts_every_program():
    assert at(1700).memory() == (1700 * MIB, 2048 * MIB)


@pytest.mark.parametrize("used, short", [(37, False), (1792, False), (1793, True), (2044, True)])
def test_the_card_is_short_when_less_than_the_engines_cache_is_free(used, short):
    assert at(used).short() is short


def missing(name):
    raise OSError(name)


@pytest.mark.parametrize("c", [card.Card("0000:01:00.0", load=missing), card.Card("0000:01:00.0", load=lambda n: NS()),
                               at(2044, "init"), at(2044, "handle"), at(2044, "memory"), at(2044, bus="0000:02:00.0")])
def test_without_an_answer_nothing_is_claimed(c):
    assert c.memory() is None and not c.short()
    assert card.notice(3.0, c) == "waiting for the GPU for 3 s"


def test_memory_is_named_only_when_the_card_is_short():
    assert "memory" not in card.notice(3.0, at(979))
    full = card.notice(3.0, at(2044))
    assert full.startswith("waiting for the GPU for 3 s: its memory is full (2044 of 2048 MiB, all programs)")
    assert card.notice(1.4, at(2044), waiting=False).startswith("the last frame took 1.4 s: its memory is full")


def test_a_frame_that_may_never_come_is_given_up_in_words():
    for used in (979, 2044):
        assert card.notice(card.LOST, at(used)).endswith("close the viewer and open it again")
    assert "close the viewer" not in card.notice(card.LOST - 1, at(979))
    assert "close the viewer" not in card.notice(card.LOST, at(979), waiting=False), "that frame did come"


def test_the_wait_ends_with_the_frame_or_with_its_patience():
    now = [0.0]

    def clock():
        now[0] += 0.01
        return now[0]

    asked = []
    assert card.wait(lambda: len(asked) == 3 or asked.append(1), 1.0, clock)
    assert len(asked) == 3
    now[0] = 0.0
    assert not card.wait(lambda: False, 0.25, clock)
    assert 0.25 <= now[0] < 0.3
    assert card.wait(lambda: True, 0.0, clock), "a finished frame is never late"


def test_the_module_needs_no_cupy():
    code = ("import sys; sys.modules['cupy'] = None\n"
            "from tropoi.representation.visual.gpu_viewer import card\n")
    subprocess.run([sys.executable, "-c", code], check=True, cwd=Path(__file__).resolve().parents[1],
                   env={"PYTHONPATH": "src", "PATH": ""})

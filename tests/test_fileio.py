from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from filings_rag import fileio
from filings_rag.fileio import atomic_save_npy, atomic_write, atomic_write_text


def test_interrupted_write_keeps_the_old_file(tmp_path: Path) -> None:
    target = tmp_path / "chunks.jsonl"
    target.write_text("complete\n", encoding="utf-8")
    with pytest.raises(RuntimeError), atomic_write(target) as f:
        f.write("half a line")
        raise RuntimeError("killed mid-write")
    assert target.read_text(encoding="utf-8") == "complete\n"
    assert list(tmp_path.iterdir()) == [target]


def test_completed_write_replaces_the_file(tmp_path: Path) -> None:
    target = tmp_path / "sub" / "a.txt"
    atomic_write_text(target, "new")
    assert target.read_text(encoding="utf-8") == "new"


def test_locked_target_is_retried_then_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "a.txt"
    calls = {"n": 0}
    real_replace = Path.replace

    def flaky_replace(self: Path, other: Path) -> Path:
        calls["n"] += 1
        if calls["n"] < 3:
            raise PermissionError("locked")
        return real_replace(self, other)

    monkeypatch.setattr(Path, "replace", flaky_replace)
    monkeypatch.setattr(fileio, "REPLACE_WAIT_S", 0)
    atomic_write_text(target, "done")
    assert target.read_text(encoding="utf-8") == "done"
    assert calls["n"] == 3


def test_locked_target_keeps_the_finished_temp_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def always_locked(self: Path, other: Path) -> Path:
        raise PermissionError("locked")

    monkeypatch.setattr(Path, "replace", always_locked)
    monkeypatch.setattr(fileio, "REPLACE_WAIT_S", 0)
    with pytest.raises(fileio.FileLockedError):
        atomic_write_text(tmp_path / "a.txt", "finished work")
    assert (tmp_path / "a.txt.tmp").read_text(encoding="utf-8") == "finished work"


def test_atomic_npy_round_trip(tmp_path: Path) -> None:
    target = tmp_path / "part.npy"
    atomic_save_npy(target, np.ones((2, 3), dtype=np.float32))
    assert np.load(target).shape == (2, 3)

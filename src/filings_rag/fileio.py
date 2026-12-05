"""Atomic file writes: content goes to a temporary file that replaces the target only once it is
complete, so an interrupted run never leaves a truncated file behind. On Windows the final rename
is retried, because antivirus or an open editor tab can hold the target briefly."""

from __future__ import annotations

import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO

import numpy as np
from numpy.typing import NDArray

REPLACE_ATTEMPTS = 20
REPLACE_WAIT_S = 0.5


class FileLockedError(PermissionError):
    pass


@contextmanager
def atomic_write(path: Path, encoding: str = "utf-8") -> Iterator[IO[str]]:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with tmp.open("w", encoding=encoding, newline="\n") as f:
            yield f
            f.flush()
            os.fsync(f.fileno())
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    replace_with_retry(tmp, path)


def atomic_write_text(path: Path, text: str) -> None:
    with atomic_write(path) as f:
        f.write(text)


def atomic_save_npy(path: Path, array: NDArray[np.float32]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with tmp.open("wb") as f:
            np.save(f, array)
            f.flush()
            os.fsync(f.fileno())
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    replace_with_retry(tmp, path)


def replace_with_retry(tmp: Path, target: Path) -> None:
    """Rename a finished temp file over the target. If the target stays locked, the temp file is
    kept so no work is lost."""
    for attempt in range(REPLACE_ATTEMPTS):
        try:
            tmp.replace(target)
            return
        except PermissionError:
            if attempt == REPLACE_ATTEMPTS - 1:
                raise FileLockedError(
                    f"{target} is locked by another program (an open editor tab?). "
                    f"The finished file was kept as {tmp}; close the program and rename it."
                ) from None
            time.sleep(REPLACE_WAIT_S)

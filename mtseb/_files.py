"""Write files so that a crash or power loss never leaves a short or empty file behind."""

import os
from collections.abc import Callable
from pathlib import Path
from typing import BinaryIO


def write_durably(path: Path, write: Callable[[BinaryIO], object]) -> None:
    """Write ``path`` through ``write``: to a part file, synced to disk, then renamed.

    Without the sync, a renamed file can survive a crash (e.g. a WSL shutdown) while its
    content does not, which leaves an empty or short file under the final name.
    """
    part = path.with_name(path.name + ".part")
    with part.open("wb") as file:
        write(file)
        file.flush()
        os.fsync(file.fileno())
    part.replace(path)
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)

from pathlib import Path

import numpy as np
import pytest

from mtseb._files import write_durably


def test_writes_the_content_and_leaves_no_part_file(tmp_path: Path) -> None:
    path = tmp_path / "vectors.npy"
    write_durably(path, lambda file: np.save(file, np.arange(3.0)))
    np.testing.assert_array_equal(np.load(path), [0.0, 1.0, 2.0])
    assert [p.name for p in tmp_path.iterdir()] == ["vectors.npy"]


def test_a_failed_write_keeps_the_old_file(tmp_path: Path) -> None:
    path = tmp_path / "info.json"
    path.write_text("old")

    def fail(file: object) -> None:
        raise RuntimeError("disk full")

    with pytest.raises(RuntimeError):
        write_durably(path, fail)
    assert path.read_text() == "old"

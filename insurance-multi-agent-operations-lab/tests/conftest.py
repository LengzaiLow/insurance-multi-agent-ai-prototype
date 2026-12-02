from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import fakes
import pytest
from fakes import STAFF_PATH, Lab

from ops_lab.staff import StaffDirectory


@pytest.fixture(autouse=True)
def _close_labs() -> Iterator[None]:
    yield
    while fakes.OPEN_LABS:
        fakes.OPEN_LABS.pop().close()


@pytest.fixture
def staff() -> StaffDirectory:
    return StaffDirectory.from_json_file(STAFF_PATH)


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "var" / "opslab.db"


@pytest.fixture
def lab(db_path: Path) -> Lab:
    return Lab(db_path)


@pytest.fixture
def make_lab(db_path: Path):
    """Factory for a Lab with custom scripted agents (closed automatically after the test)."""

    def factory(**kwargs) -> Lab:
        return Lab(db_path, **kwargs)

    return factory

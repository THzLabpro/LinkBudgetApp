from pathlib import Path
import os
import pytest


@pytest.fixture
def project_root():
    return Path(__file__).resolve().parents[2]


@pytest.fixture
def frozen_reference():
    root = os.environ.get("ITU_REFERENCE_ROOT")
    if not root:
        pytest.skip("ITU reference documents are not configured")
    path = Path(root) / "data/reference"
    if not path.is_dir():
        pytest.skip("ITU reference documents are unavailable")
    return path

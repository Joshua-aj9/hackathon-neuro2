import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def fixture_dir(tmp_path_factory):
    """Fresh SYNTHETIC fixtures in a temp dir (never the repo's data/fixtures/)."""
    out = tmp_path_factory.mktemp("fixtures")
    subprocess.run([sys.executable, str(ROOT / "data" / "fixtures" / "make_fixture.py"), str(out)],
                   check=True, capture_output=True)
    return out

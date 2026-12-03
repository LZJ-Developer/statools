"""One version, and it is the repository's.

The venv that validates a checkout can hold an older installed statools. When
the rendered metadata won, `skill --check` passed against that older answer and
shipped a plugin manifest declaring 0.2.1 while `pyproject.toml` said 0.3.0.
So a checkout answers from its own project file, and the shipped manifest is
compared against the same answer.
"""
import json
import tomllib
from pathlib import Path

import statools
from statools._skill import DEFAULT_ROOT, MANIFEST


def test_a_checkout_reports_its_own_pyproject_version():
    pj = Path(statools.__file__).resolve().parents[2] / "pyproject.toml"
    if not pj.is_file():
        return  # an installed wheel has no project file beside it
    declared = tomllib.loads(pj.read_text())["project"]["version"]
    assert statools.__version__ == declared


def test_the_shipped_plugin_manifest_declares_the_same_version():
    manifest = json.loads((DEFAULT_ROOT / MANIFEST).read_text())
    assert manifest["version"] == statools.__version__

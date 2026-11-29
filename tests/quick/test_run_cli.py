"""``python -m statools run``: an in-place result reaches the disk.

A tool handed an AnnData writes into it and returns it, so the dataclass
collector sees no arrays and the run used to vanish behind exit 0. The stub
carries the four attributes the CLI ducks-types on, so this test needs
neither anndata nor a device.
"""
import contextlib
import io
import json
import tempfile
from pathlib import Path

import numpy as np

import statools
from statools.__main__ import run_cli
from statools._registry import TOOLS


class _StubAnnData:
    """The four attributes ``run_cli`` checks, nothing else."""

    def __init__(self, record=True):
        self.uns = {
            "stubtool_summary": {"n_domains": 2,
                                 "domains": {"0": 2, "1": 1}},
        }
        if record:
            self.uns["statools"] = {"record": {"schema": "statools.run/1",
                                               "tool": "stubtool"}}
        self.obs = {"domain": np.array([0, 0, 1])}
        self.obsm = {"STUB": np.zeros((3, 2), np.float32)}

    def write_h5ad(self, path):
        Path(path).write_text("stub h5ad\n")


def _run(tmp, **kwargs):
    """Run the CLI against a registered stub, returning (code, out, stdout)."""
    def stubtool(data, **params):
        return _StubAnnData(**kwargs)

    np.savez(tmp / "in.npz", x=np.zeros((3, 2), np.float32),
             coords=np.zeros((3, 2), np.float64))
    # A registered name and a package attribute are all `run` looks up;
    # both come back out in `finally` so the registry stays the 14 tools.
    statools.stubtool = stubtool
    TOOLS["stubtool"] = {"name": "stubtool"}
    captured = io.StringIO()
    try:
        with contextlib.redirect_stdout(captured):
            code = run_cli(["stubtool", "--in", str(tmp / "in.npz"),
                            "--out", str(tmp / "out")])
    finally:
        del TOOLS["stubtool"]
        del statools.stubtool
    return code, tmp / "out", captured.getvalue()


def test_run_persists_an_in_place_result_as_three_files():
    with tempfile.TemporaryDirectory() as td:
        code, out, printed = _run(Path(td))
        assert code == 0
        assert (out / "results.h5ad").read_text() == "stub h5ad\n"
        assert json.loads((out / "run.manifest.json").read_text()) == {
            "schema": "statools.run/1", "tool": "stubtool"}
        assert json.loads((out / "summary.json").read_text()) == {
            "n_domains": 2, "domains": {"0": 2, "1": 1}}
        assert json.loads(printed)["missing"] == []


def test_a_missing_record_is_named_not_turned_into_a_failure():
    """The run finished; what it lacks is evidence, which is not a failure."""
    with tempfile.TemporaryDirectory() as td:
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code, out, printed = _run(Path(td), record=False)
        assert code == 0 and (out / "results.h5ad").exists()
        assert not (out / "run.manifest.json").exists()
        assert json.loads(printed)["missing"] == ["run.manifest.json"]
        assert "run.manifest.json was not written" in err.getvalue()


def test_a_used_out_directory_is_never_overwritten():
    """A second run into a directory that holds a manifest gets its own child.

    The first run's manifest may be the only copy of a number somebody cites;
    overwriting it silently is the failure this guards.
    """
    from statools.__main__ import _fresh_out

    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "one"
        first = _fresh_out(out)
        assert first == out
        (out / "run.manifest.json").write_text("{}", encoding="utf-8")
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            second = _fresh_out(out)
        assert second.parent == out and second != out
        assert second.is_dir()
        assert "already holds a run" in err.getvalue()


def test_an_out_directory_without_a_manifest_is_reused():
    from statools.__main__ import _fresh_out

    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "one"
        out.mkdir()
        (out / "notes.txt").write_text("mine", encoding="utf-8")
        assert _fresh_out(out) == out

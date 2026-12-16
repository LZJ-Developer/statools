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


class _VerbStub:
    """AnnData-like enough for st.link and the CLI's output writer."""

    def __init__(self):
        gx, gy = np.meshgrid(np.arange(4) * 100.0, np.arange(3) * 100.0)
        self.obs = {}
        self.obsm = {"spatial": np.stack([gx.ravel(), gy.ravel()], axis=1)}
        self.layers = {}
        self.uns = {}
        self.X = np.zeros((12, 3), np.float32)
        self.obs_names = np.array([f"s{i}" for i in range(12)])
        self.n_obs = 12
        self.n_vars = 3

    def write_h5ad(self, path):
        Path(path).write_text("verb h5ad\n")


def _invoke_cli(argv, data):
    import statools._cli as cli

    old = cli._load_input
    cli._load_input = lambda path: (data, {str(path): "stub"})
    out, err = io.StringIO(), io.StringIO()
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = run_cli(argv)
    finally:
        cli._load_input = old
    return code, out.getvalue(), err.getvalue()


def test_link_verb_cli_writes_the_registered_object():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        out = tmp / "out"
        code, printed, err = _invoke_cli(
            ["link", "--in", "in.h5ad", "--out", str(out),
             "--params", '{"radius": 150}'], _VerbStub())
        assert code == 0, err
        assert (out / "results.h5ad").read_text() == "verb h5ad\n"
        assert json.loads((out / "summary.json").read_text()) == {
            "links": ["spatial"]}
        assert not (out / "run.manifest.json").exists()
        report = json.loads(printed)
        assert report["tool"] == "link" and report["missing"] == []


def test_verb_cli_passes_method_links_key_and_params():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        out = tmp / "out"
        stub = _VerbStub()
        calls = []

        def fake_domain(data, *, method, links, key_added, **params):
            calls.append((method, links, key_added, params))
            data.uns["statools"] = {
                "runs": {method: {"schema": "statools.run/1",
                                  "tool": method}}}
            data.uns[f"summary_{method}"] = {"ok": True}
            return data

        old = statools.domain
        statools.domain = fake_domain
        try:
            code, printed, err = _invoke_cli(
                ["domain", "--in", "in.h5ad", "--out", str(out),
                 "--method", "stagate", "--links", '{"spatial": "alt"}',
                 "--key-added", "dom", "--params", '{"n_epochs": 10}'],
                stub)
        finally:
            statools.domain = old
        assert code == 0, err
        assert calls == [("stagate", {"spatial": "alt"}, "dom",
                          {"n_epochs": 10})]
        assert (out / "results.h5ad").read_text() == "verb h5ad\n"
        assert json.loads((out / "summary.json").read_text()) == {"ok": True}
        assert json.loads((out / "run.manifest.json").read_text())["tool"] \
            == "stagate"
        assert json.loads(printed)["missing"] == []


def test_verb_cli_requires_method_and_reports_tool_errors():
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "out"
        code, _printed, err = _invoke_cli(
            ["domain", "--in", "in.h5ad", "--out", str(out)], _VerbStub())
        assert code == 2 and "--method" in err
        code, _printed, err = _invoke_cli(
            ["domain", "--in", "in.h5ad", "--out", str(out),
             "--method", "stagate", "--params", "[]"], _VerbStub())
        assert code == 2 and "--params" in err

        def bad_domain(data, **kwargs):
            raise statools.errors.ToolError(
                "invalid_parameter", "bad input", fix="use a better value")

        old = statools.domain
        statools.domain = bad_domain
        try:
            code, _printed, err = _invoke_cli(
                ["domain", "--in", "in.h5ad", "--out", str(out),
                 "--method", "stagate"], _VerbStub())
        finally:
            statools.domain = old
        assert code == 1
        report = json.loads(err)
        assert report["error"] == "invalid_parameter" and report["fix"]

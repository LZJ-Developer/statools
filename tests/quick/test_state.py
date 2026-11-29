"""What a re-run leaves behind, and what it must clean up.

An agent retries. These checks hold the two promises ``publish`` makes: a key
the run no longer writes is removed (SEAREG's motif activity, STAVAG's module
table), and a second tool's record survives the first tool running again.
"""
from statools import _state


class _Obj:
    """The three mappings a tool writes into, and nothing else."""

    def __init__(self, **uns):
        self.obs, self.obsm = {}, {}
        self.uns = dict(uns)


def _prov(tool, sha="0" * 64):
    return {"tool": tool, "record": {"schema": "statools.run/1", "tool": tool,
                                     "sha": sha}}


def test_a_key_this_run_no_longer_writes_is_removed():
    # SEAREG writes seareg_motif only when motifs were given. The second run
    # must not leave the first run's motif activity on the object.
    obj = _Obj(seareg={"old": True}, seareg_motif={"activity": 1.0})
    _state.publish(obj, "seareg", _prov("seareg"), obsm=("SEAREG",),
                   obs=("seareg_domain",), uns=("seareg",))
    assert "seareg_motif" not in obj.uns
    assert "seareg" in obj.uns                      # rewritten by this run
    assert obj.uns["statools"]["tool"] == "seareg"


def test_a_key_this_run_still_writes_survives():
    obj = _Obj(seareg={"old": True}, seareg_motif={"activity": 1.0})
    _state.publish(obj, "seareg", _prov("seareg"),
                   uns=("seareg", "seareg_motif"))
    assert "seareg_motif" in obj.uns


def test_a_shared_key_that_does_not_name_the_tool_is_never_deleted():
    # obs['domain'] is written by stagate, staligner and stamarker. Removing it
    # on a stagate run that did not write it would delete another tool's result.
    obj = _Obj()
    obj.obs["domain"] = [0, 1]
    _state.publish(obj, "stagate", _prov("stagate"), obs=("domain",))
    assert obj.obs["domain"] == [0, 1]
    _state.publish(obj, "stagate", _prov("stagate"), obs=())
    assert obj.obs["domain"] == [0, 1]


def test_the_embedding_prefix_still_names_the_tool():
    obj = _Obj()
    obj.obsm["X_stacame"] = [[0.0]]
    obj.obsm["X_other"] = [[1.0]]
    _state.publish(obj, "stacame", _prov("stacame"), obsm=())
    assert "X_stacame" not in obj.obsm
    assert "X_other" in obj.obsm


def test_two_tools_keep_one_record_each():
    obj = _Obj()
    _state.publish(obj, "stagate", _prov("stagate"), obs=("domain",))
    _state.publish(obj, "stamarker", _prov("stamarker"), obs=("domain",))
    runs = obj.uns["statools"]["runs"]
    assert sorted(runs) == ["stagate", "stamarker"]
    assert obj.uns["statools"]["record"]["tool"] == "stamarker"


def test_running_the_same_tool_twice_replaces_its_record_in_place():
    obj = _Obj()
    _state.publish(obj, "stagate", _prov("stagate", sha="a" * 64))
    _state.publish(obj, "stagate", _prov("stagate", sha="b" * 64))
    runs = obj.uns["statools"]["runs"]
    assert list(runs) == ["stagate"]
    assert runs["stagate"]["sha"] == "b" * 64


def test_the_manifest_stays_the_latest_record_not_the_history():
    # run.manifest.json writes uns['statools']['record']; the history lives
    # beside it, so a manifest never grows another tool's runs into it.
    obj = _Obj()
    _state.publish(obj, "stagate", _prov("stagate"))
    record = obj.uns["statools"]["record"]
    assert "runs" not in record

"""What a re-run leaves behind, and what it must clean up.

An agent retries. These checks hold the two promises ``publish`` makes: a key
the run no longer writes is removed (SEAREG's motif activity, STAVAG's module
table), and a second tool's record survives the first tool running again.
"""
from statools import _state
from statools._runrecord import fingerprint


class _Obj:
    """The three mappings a tool writes into, and nothing else."""

    def __init__(self, **uns):
        self.obs, self.obsm = {}, {}
        self.uns = dict(uns)


def _prov(tool, sha="0" * 64, *, reads=(), writes=()):
    return {"tool": tool, "record": {
        "schema": "statools.run/1", "tool": tool, "sha": sha,
        "inputs": {k: {"sha256": v} for k, v in reads},
        "outputs": {k: {"sha256": v} for k, v in writes}}}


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


def test_a_record_points_at_the_runs_that_made_its_input():
    # The chain is what lets a reader walk a result back to the runs behind the
    # data it consumed: an input digest that an earlier run lists as its
    # output. It stores one hash per upstream tool, never a copy.
    obj = _Obj()
    _state.publish(obj, "stagate", _prov("stagate", writes=[("labels", "a" * 64)]))
    _state.publish(obj, "stamarker",
                   _prov("stamarker", reads=[("labels", "a" * 64)],
                         writes=[("markers", "b" * 64)]))
    runs = obj.uns["statools"]["runs"]
    assert obj.uns["statools"]["record"]["upstream_runs"] == {
        "stagate": fingerprint(runs["stagate"])}


def test_sharing_an_object_is_not_ancestry():
    # stagate and stamarker both write obs['domain']; neither read the other.
    # A chain built from co-tenancy would claim they did.
    obj = _Obj()
    _state.publish(obj, "stagate", _prov("stagate", writes=[("labels", "a" * 64)]))
    _state.publish(obj, "stamarker", _prov("stamarker", writes=[("markers", "b" * 64)]))
    assert "upstream_runs" not in obj.uns["statools"]["record"]


def test_a_first_run_carries_no_chain():
    obj = _Obj()
    _state.publish(obj, "stagate", _prov("stagate"))
    assert "upstream_runs" not in obj.uns["statools"]["record"]


def test_a_rerun_does_not_point_at_itself():
    obj = _Obj()
    _state.publish(obj, "stagate", _prov("stagate", writes=[("labels", "a" * 64)]))
    _state.publish(obj, "stagate",
                   _prov("stagate", sha="b" * 64, reads=[("labels", "a" * 64)]))
    assert "upstream_runs" not in obj.uns["statools"]["record"]


def test_a_multisection_run_keeps_each_sections_own_manifest():
    # One provenance dict published onto two objects: the second object's
    # record must not re-shape the first object's.
    obj1, obj2 = _Obj(), _Obj()
    prov = _prov("stacame", reads=[("counts", "a" * 64)])
    obj1.uns["statools"] = {"runs": {"stamarker": {
        "outputs": {"markers": {"sha256": "b" * 64}}}}}
    obj2.uns["statools"] = {"runs": {"stagate": {
        "outputs": {"labels": {"sha256": "a" * 64}}}}}
    _state.publish(obj1, "stacame", prov)
    _state.publish(obj2, "stacame", prov)
    assert "upstream_runs" not in obj1.uns["statools"]["record"]
    assert list(obj2.uns["statools"]["record"]["upstream_runs"]) == ["stagate"]

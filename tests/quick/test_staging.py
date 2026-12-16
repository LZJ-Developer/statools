"""The staging write proxy for spatial verbs (ADR 0013).

Low-level entry points run unchanged against an AnnData-like object without
touching it: array reads are read-only views, slot writes and provenance land
in an overlay, and ``commit_outputs`` writes validated role keys only once
every role has been checked.
"""
import numpy as np

from statools import _staging, _state
from statools._staging import StagingAnnData, commit_outputs


class _Obj:
    """The AnnData-like surface the proxy and the low-level entries read."""

    def __init__(self, n_obs=3, n_vars=2):
        self.obs = {}
        self.obsm = {}
        self.layers = {}
        self.obsp = {}
        self.uns = {}
        self.X = np.arange(n_obs * n_vars, dtype=np.float32).reshape(n_obs, n_vars)
        self.n_obs = n_obs
        self.n_vars = n_vars


class _Series:
    """A pandas-Series-like value carrying an ndarray in ``.values``."""

    def __init__(self, values):
        self.values = values


class _Spec:
    """The two MethodSpec attributes staging reads: method and result_roles."""

    def __init__(self, result_roles, method="stagate"):
        self.method = method
        self.result_roles = result_roles


def _roles():
    return {
        "domain": ("obs", "domain", False),
        "embedding": ("obsm", "STAGATE", False),
        "denoised": ("layers", "STAGATE_ReX", False),
    }


def _outputs(domain, embedding, denoised):
    return {
        "obs": {"domain": domain},
        "obsm": {"STAGATE": embedding},
        "layers": {"STAGATE_ReX": denoised},
    }


def _prov(tool):
    return {"tool": tool, "record": {
        "schema": "statools.run/1", "tool": tool, "inputs": {}, "outputs": {}}}


def _write_fails(view):
    try:
        view[0, 0] = 99.0
    except ValueError:
        return True
    return False


def _delete_fails(mapping, key):
    try:
        del mapping[key]
    except KeyError:
        return True
    return False


def test_proxy_is_not_a_dict_and_exposes_all_slots():
    real = _Obj()
    proxy = StagingAnnData(real)
    assert not isinstance(proxy, dict)
    assert _staging.SLOTS == ("obs", "obsm", "layers", "obsp", "uns")
    assert all(getattr(proxy, slot) is not None for slot in _staging.SLOTS)
    assert proxy.n_obs == 3 and proxy.n_vars == 2


def test_slot_and_X_reads_are_readonly_views_of_real_arrays():
    real = _Obj()
    real.obs["labels"] = _Series(np.array([0, 1, 0]))
    real.obsm["X_pca"] = np.arange(6.0).reshape(3, 2)
    real.layers["counts"] = np.ones((3, 2), dtype=np.float32)
    proxy = StagingAnnData(real)

    obsm = proxy.obsm["X_pca"]
    counts = proxy.layers["counts"]
    labels = proxy.obs["labels"]
    x = proxy.X
    assert isinstance(obsm, np.ndarray) and isinstance(counts, np.ndarray)
    assert isinstance(labels, np.ndarray) and isinstance(x, np.ndarray)
    assert not obsm.flags.writeable and not counts.flags.writeable
    assert not labels.flags.writeable and not x.flags.writeable
    assert real.obsm["X_pca"].flags.writeable
    assert real.layers["counts"].flags.writeable
    assert real.obs["labels"].values.flags.writeable
    assert real.X.flags.writeable
    assert np.array_equal(obsm, real.obsm["X_pca"])
    assert np.array_equal(counts, real.layers["counts"])
    assert np.array_equal(labels, real.obs["labels"].values)
    assert np.array_equal(x, real.X)


def test_forwarded_ndarray_attributes_are_readonly_views():
    real = _Obj()
    real.coords = np.array([[1.0, 2.0], [3.0, 4.0]])
    proxy = StagingAnnData(real)
    coords = proxy.coords
    assert isinstance(coords, np.ndarray) and not coords.flags.writeable
    assert real.coords.flags.writeable
    assert np.array_equal(coords, real.coords)


def test_in_place_assignment_to_views_raises_and_leaves_real_unchanged():
    real = _Obj()
    real.obsm["X_pca"] = np.zeros((3, 2))
    real.layers["counts"] = np.ones((3, 2))
    proxy = StagingAnnData(real)
    x_before = real.X.copy()
    obsm_before = real.obsm["X_pca"].copy()
    counts_before = real.layers["counts"].copy()

    assert _write_fails(proxy.X)
    assert _write_fails(proxy.obsm["X_pca"])
    assert _write_fails(proxy.layers["counts"])
    assert np.array_equal(real.X, x_before)
    assert np.array_equal(real.obsm["X_pca"], obsm_before)
    assert np.array_equal(real.layers["counts"], counts_before)
    assert real.X.flags.writeable and real.obsm["X_pca"].flags.writeable


def test_proxy_writes_stay_in_overlay_and_do_not_touch_real():
    real = _Obj()
    real.obsm["X_pca"] = np.ones((3, 2))
    proxy = StagingAnnData(real)
    domain = np.array([0, 1, 2])
    embedding = np.arange(6.0).reshape(3, 2)
    denoised = np.zeros((3, 2), dtype=np.float32)
    proxy.obs["domain"] = domain
    proxy.obsm["embedding"] = embedding
    proxy.layers["denoised"] = denoised
    proxy.obsp["graph"] = np.eye(3)
    proxy.uns["summary"] = {"n": 3}

    assert "domain" not in real.obs
    assert "embedding" not in real.obsm and set(real.obsm) == {"X_pca"}
    assert "denoised" not in real.layers and "graph" not in real.obsp
    assert real.uns == {}
    assert proxy.obs["domain"] is domain
    assert proxy.obsm["embedding"] is embedding

    outputs = proxy.outputs()
    assert set(outputs) == set(_staging.SLOTS)
    assert outputs["obs"]["domain"] is domain
    assert outputs["obsm"]["embedding"] is embedding
    assert outputs["uns"]["summary"] is proxy.uns["summary"]
    outputs["obs"]["extra"] = domain
    assert "extra" not in proxy.obs


def test_overlay_wins_over_underlying_without_mutating_real():
    real = _Obj()
    real.obs["domain"] = np.array([9, 9, 9])
    proxy = StagingAnnData(real)
    staged = np.array([0, 1, 0])
    proxy.obs["domain"] = staged
    assert proxy.obs["domain"] is staged
    assert np.array_equal(real.obs["domain"], [9, 9, 9])


def test_iteration_yields_overlay_keys_first_then_underlying():
    real = _Obj()
    real.obs["old"] = np.array([0, 0, 0])
    real.obs["shared"] = np.array([1, 1, 1])
    proxy = StagingAnnData(real)
    shared = np.array([3, 3, 3])
    proxy.obs["new"] = np.array([2, 2, 2])
    proxy.obs["shared"] = shared
    assert list(proxy.obs) == ["new", "shared", "old"]
    assert len(proxy.obs) == 3
    assert "old" in proxy.obs and "missing" not in proxy.obs
    assert proxy.obs["shared"] is shared


def test_deleting_underlying_key_hides_it_only_in_this_view():
    real = _Obj()
    real.obs["batch"] = np.array([0, 1, 0])
    proxy = StagingAnnData(real)
    del proxy.obs["batch"]
    assert "batch" not in proxy.obs
    assert list(proxy.obs) == [] and len(proxy.obs) == 0
    assert "batch" in real.obs
    assert np.array_equal(real.obs["batch"], [0, 1, 0])
    assert "batch" in StagingAnnData(real).obs
    assert _delete_fails(proxy.obs, "missing")

    proxy.obs["batch"] = np.array([2, 2, 2])
    assert "batch" in proxy.obs
    assert np.array_equal(proxy.obs["batch"], [2, 2, 2])
    assert np.array_equal(real.obs["batch"], [0, 1, 0])


def test_deleting_overlay_key_also_hides_underlying_copy():
    real = _Obj()
    real.obs["shared"] = np.array([0, 0, 0])
    proxy = StagingAnnData(real)
    proxy.obs["shared"] = np.array([1, 1, 1])
    del proxy.obs["shared"]
    assert "shared" not in proxy.obs
    assert np.array_equal(real.obs["shared"], [0, 0, 0])


def test_publish_on_proxy_writes_only_overlay_uns():
    real = _Obj()
    real.uns["keep"] = {"value": 1}
    proxy = StagingAnnData(real)
    proxy.obs["domain"] = np.array([0, 1, 0])
    proxy.obsm["STAGATE"] = np.ones((3, 2))
    proxy.layers["STAGATE_ReX"] = np.zeros((3, 2))
    _state.publish(
        proxy, "stagate", _prov("stagate"),
        writes={"obs": ("domain",), "obsm": ("STAGATE",),
                "layers": ("STAGATE_ReX",)},
    )
    staged = proxy.uns["statools"]
    assert proxy.published() is staged
    assert staged["tool"] == "stagate"
    assert staged["runs"]["stagate"]["tool"] == "stagate"
    assert "statools" not in real.uns
    assert real.uns == {"keep": {"value": 1}}
    assert real.obs == {} and real.obsm == {} and real.layers == {}


def test_commit_outputs_writes_role_keys_with_same_objects():
    real = _Obj()
    domain = np.array([0, 1, 2], dtype=np.int32)
    embedding = np.arange(6.0).reshape(3, 2)
    denoised = np.ones((3, 2), dtype=np.float32)
    written, cleanup = commit_outputs(
        real, _Spec(_roles()), _outputs(domain, embedding, denoised))
    assert real.obs["domain_stagate"] is domain
    assert real.obsm["embedding_stagate"] is embedding
    assert real.layers["denoised_stagate"] is denoised
    assert written == {
        "domain": ("obs", "domain_stagate"),
        "embedding": ("obsm", "embedding_stagate"),
        "denoised": ("layers", "denoised_stagate"),
    }
    assert list(written) == ["domain", "embedding", "denoised"]
    assert cleanup == []


def test_commit_outputs_validates_all_roles_before_writing():
    real = _Obj()
    outputs = {
        "obs": {"domain": np.array([0, 1, 2])},
        "obsm": {"STAGATE": np.ones((3, 2))},
    }
    try:
        commit_outputs(real, _Spec(_roles()), outputs)
    except RuntimeError as exc:
        message = str(exc)
    else:
        raise AssertionError("missing required role must raise RuntimeError")
    assert "stagate" in message and "denoised" in message
    assert "STAGATE_ReX" in message
    assert real.obs == {} and real.obsm == {} and real.layers == {}


def test_key_added_renames_only_primary_and_cleanup_skips_targets():
    real = _Obj()
    domain = np.array([0, 1, 2], dtype=np.int32)
    embedding = np.arange(6.0).reshape(3, 2)
    denoised = np.ones((3, 2), dtype=np.float32)
    written, cleanup = commit_outputs(
        real, _Spec(_roles()), _outputs(domain, embedding, denoised),
        key_added="my_domains")
    assert real.obs["my_domains"] is domain
    assert "domain_stagate" not in real.obs
    assert real.obsm["embedding_stagate"] is embedding
    assert real.layers["denoised_stagate"] is denoised
    assert written["domain"] == ("obs", "my_domains")
    assert written["embedding"] == ("obsm", "embedding_stagate")
    assert written["denoised"] == ("layers", "denoised_stagate")
    assert cleanup == [("obs", "domain_stagate")]
    assert ("obs", "my_domains") not in cleanup


def test_optional_skipped_role_is_cleaned_not_required():
    real = _Obj()
    roles = {
        "domain": ("obs", "domain", False),
        "motif": ("uns", "motif", True),
    }
    domain = np.array([0, 1, 2])
    written, cleanup = commit_outputs(
        real, _Spec(roles, method="demo"),
        {"obs": {"domain": domain}, "uns": {}})
    assert real.obs["domain_demo"] is domain
    assert written == {"domain": ("obs", "domain_demo")}
    assert cleanup == [("uns", "motif_demo")]


def test_optional_present_role_is_written_and_not_cleaned():
    real = _Obj()
    roles = {
        "domain": ("obs", "domain", False),
        "motif": ("uns", "motif", True),
    }
    domain = np.array([0, 1, 2])
    motif = {"activity": np.array([1.0, 2.0])}
    written, cleanup = commit_outputs(
        real, _Spec(roles, method="demo"),
        {"obs": {"domain": domain}, "uns": {"motif": motif}})
    assert real.uns["motif_demo"] is motif
    assert written == {
        "domain": ("obs", "domain_demo"),
        "motif": ("uns", "motif_demo"),
    }
    assert cleanup == []


def test_commit_many_validates_every_object_before_writing_any():
    first, second = _Obj(), _Obj()
    complete = _outputs(np.array([0, 1, 2]), np.ones((3, 2)),
                        np.zeros((3, 2)))
    missing = {"obs": {"domain": np.array([0, 1, 2])},
               "obsm": {"STAGATE": np.ones((3, 2))}}
    try:
        _staging.commit_many({"first": first, "second": second},
                             _Spec(_roles()),
                             {"first": complete, "second": missing})
    except RuntimeError as exc:
        assert "denoised" in str(exc)
    else:
        raise AssertionError("missing required role must raise RuntimeError")
    assert first.obs == {} and second.obs == {}
    assert first.obsm == {} and second.obsm == {}
    assert first.layers == {} and second.layers == {}

    commits = _staging.commit_many({"first": first, "second": second},
                                   _Spec(_roles()),
                                   {"first": complete, "second": complete})
    assert commits["first"][0]["domain"] == ("obs", "domain_stagate")
    assert commits["second"][0]["domain"] == ("obs", "domain_stagate")
    assert first.obsm["embedding_stagate"] is complete["obsm"]["STAGATE"]
    assert second.obsm["embedding_stagate"] is complete["obsm"]["STAGATE"]

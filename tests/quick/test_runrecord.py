"""The run record: what it keeps, and the one thing it must not say."""
import json

import numpy as np

from statools import _runrecord as rec


def test_digest_separates_dtype_and_shape():
    a = np.arange(6, dtype=np.float32).reshape(2, 3)
    assert rec.digest(a)["sha256"] == rec.digest(a.copy())["sha256"]
    assert rec.digest(a)["sha256"] != rec.digest(a.astype(np.float64))["sha256"]
    assert rec.digest(a)["sha256"] != rec.digest(a.reshape(3, 2))["sha256"]
    assert rec.digest(a)["shape"] == [2, 3]


def test_digest_of_object_labels_follows_content_not_pointers():
    # Two equal label arrays built independently hold different Python string
    # objects. Hashing tobytes() wrote the pointers, so the same labels hashed
    # differently and the digest was not stable across processes.
    def build():
        return np.array([f"domain_{i}" for i in range(4)], dtype=object)

    a, b = build(), build()
    assert a[0] is not b[0]                     # the reproduction
    assert np.array_equal(a, b)
    assert rec.digest(a)["sha256"] == rec.digest(b)["sha256"]

    changed = a.copy()
    changed[2] = "domain_9"
    assert rec.digest(changed)["sha256"] != rec.digest(a)["sha256"]


def test_digest_of_a_string_array_is_content_encoded_too():
    # A '<U' array does not hold pointers, but it goes through the same
    # element encoder so string and object labels follow one rule.
    a = np.array(["a", "b"], dtype=str)
    assert rec.digest(a)["sha256"] == rec.digest(a.copy())["sha256"]
    assert rec.digest(a)["sha256"] != rec.digest(
        np.array(["a", "c"], dtype=str))["sha256"]
    # The same text in an object array is still a different dtype.
    assert rec.digest(a)["sha256"] != rec.digest(
        np.array(["a", "b"], dtype=object))["sha256"]


def test_digest_of_object_elements_keeps_the_kind():
    # 'a' and 1 are different inputs, both living in an object array.
    assert (rec.digest(np.array(["1"], dtype=object))["sha256"]
            != rec.digest(np.array([1], dtype=object))["sha256"])
    assert (rec.digest(np.array([None], dtype=object))["sha256"]
            != rec.digest(np.array([""], dtype=object))["sha256"])


def test_digest_refuses_an_object_it_cannot_encode():
    try:
        rec.digest(np.array([{"label": "a"}], dtype=object))
    except TypeError as exc:
        assert "dict" in str(exc)
    else:
        raise AssertionError("digest hashed an arbitrary object")


def test_param_keeps_the_rule_and_only_real_evidence():
    p = rec.param(7, "2 x median NN spacing", {"nn_p50": 3.4})
    assert p == {"value": 7, "rule": "2 x median NN spacing",
                 "evidence": {"nn_p50": 3.4}}
    assert "evidence" not in rec.param(42, "tool default (unchanged)")


def test_manifest_has_no_verdict_field():
    # The producer says what it computed and how stable it is; whether that
    # answers the question is not visible from inside the package.
    m = rec.build(tool="t", params={}, determinism={"class": "seed_sensitive"})
    assert m["schema"] == rec.SCHEMA
    assert m["status"] == "completed"
    for word in ("verdict", "passed", "audit", "valid"):
        assert word not in m


def test_write_round_trips_numpy_values():
    import tempfile
    from pathlib import Path

    m = rec.build(tool="t", params={"k": rec.param(np.int64(3), "caller")},
                  outputs={"z": rec.digest(np.zeros((2, 2), np.float32))})
    with tempfile.TemporaryDirectory() as td:
        path = rec.write(m, Path(td) / "run.manifest.json")
        back = json.loads(path.read_text())
    assert back["params"]["k"]["value"] == 3
    assert back["outputs"]["z"]["shape"] == [2, 2]


def test_stagate_records_how_radius_was_chosen():
    # The host half of stagate, so this tier never builds a device. The claim
    # Fig. 2 makes is "chosen from the data, not a default", and the record is
    # the only place that is checkable: the rule names the measurement and the
    # evidence is the measurement itself.
    from statools.stagate import _params_record

    p = _params_record("spatial", 3, 150, 74.9, 1000, 3000, "seurat", 42,
                       "mclust_eee", 2871)
    assert p["radius"] == {"value": 150, "rule": "2 x median NN spacing",
                           "evidence": {"nn_p50": 74.9}}
    assert p["n_domains"]["rule"] == "caller"
    assert p["seed"]["rule"] == "tool default (unchanged)"
    assert p["cluster"]["rule"] == "tool default (unchanged)"
    assert p["n_hvg"]["evidence"]["selected"] == 2871


def test_stagate_marks_a_supplied_radius_as_the_callers():
    from statools.stagate import _params_record

    p = _params_record("spatial", 7, 200, None, 1000, 3000, "seurat", 42,
                       "mclust_eee", 3000)
    assert p["radius"] == {"value": 200, "rule": "caller"}


def test_stagate_records_the_clustering_engine_by_name():
    # The engine is part of the result: the record carries the resolved name,
    # never "callable". A named custom callable is a caller-supplied engine.
    from statools.stagate import _params_record

    p = _params_record("spatial", 3, 150, 74.9, 1000, 3000, "seurat", 42,
                       "test_blob", 2871, "caller-supplied callable")
    assert p["cluster"] == {"value": "test_blob",
                            "rule": "caller-supplied callable"}


def test_a_swept_domain_count_records_the_clause_and_the_curve():
    # "The engine chose 7" and "the caller typed 7" are the same int in the
    # output and different claims in the record: the first has to carry the
    # range it was chosen in and the curve it was chosen from, or a reviewer
    # has no way to tell it from a number copied off a tutorial.
    from statools.stagate import _params_record

    clustering = {
        "n_domains": 7,
        "n_domains_rule": "mclust EEE BIC over G in 4..12 (pre-declared)",
        "bic": {"4": -900.0, "7": -800.0, "12": -950.0},
        "bic_margin": 100.0,
        "ambiguous_frac": 0.01,
        "resolved": True,
        "why_unresolved": None,
    }
    p = _params_record("spatial", None, 150, 74.9, 1000, 3000, "seurat", 42,
                       "mclust_eee", 2871, None, clustering)
    domains = p["n_domains"]
    assert domains["value"] == 7
    assert domains["rule"].startswith("mclust EEE BIC over G in 4..12")
    assert domains["evidence"]["bic"]["7"] == -800.0
    assert domains["evidence"]["bic_margin"] == 100.0
    assert domains["evidence"]["resolved"] is True

    # A count the caller typed keeps the short rule and carries no curve.
    typed = _params_record("spatial", 5, 150, 74.9, 1000, 3000, "seurat", 42,
                           "mclust_eee", 2871)
    assert typed["n_domains"] == {"value": 5, "rule": "caller"}


def test_the_tutorial_count_is_named_as_a_convention():
    # 7 is the authors' count for one dataset. Calling it "tool default" hid
    # that; the record now says what it is, so a reader can tell a convention
    # from a measurement.
    from statools.stagate import _params_record

    p = _params_record("spatial", 7, 150, None, 1000, 3000, "seurat", 42,
                       "mclust_eee", 2871)
    assert p["n_domains"]["rule"] == ("the tutorial's count "
                                      "(comparable to a published ARI)")
    typed = _params_record("spatial", 5, 150, None, 1000, 3000, "seurat", 42,
                           "mclust_eee", 2871)
    assert typed["n_domains"] == {"value": 5, "rule": "caller"}

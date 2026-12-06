import pytest

from evo.revision import Alternative, CompletedTask, Observation, revise


def task():
    return CompletedTask("t1", "sort correctly", "original", "trace:1",
                         "outcome:1", ("normal", "edge"))


def run(candidates, scores, **kwargs):
    records = {}
    def replay(t, approach, case, trial):
        ref = f"{approach}:{case}:{trial}"
        records[ref] = scores[approach](case)
        return ref
    def evaluate(t, case, ref):
        q, cost, duration, gate = records[ref]
        return Observation(q, cost, duration, gate, ref)
    return revise(task(), lambda t: (Alternative(c, "test alternative") for c in candidates),
                  replay, evaluate, evaluator_ref="fixed-v1", **kwargs)


def test_improvement_and_regression():
    r = run(["better", "worse"], {
        "original": lambda c: (1, 5, 5, True),
        "better": lambda c: (1, 2, 3, True),
        "worse": lambda c: (0.8 if c == "edge" else 1, 1, 1, True),
    })
    assert [x.verdict for x in r.results] == ["recommended", "rejected"]
    assert len(r.baseline) == 6
    assert r.evidence()["task"]["trace_ref"] == "trace:1"


def test_gate_cannot_be_bypassed_by_savings():
    r = run(["bad"], {"original": lambda c: (1, 5, 5, True),
                      "bad": lambda c: (1, 0, 0, False)})
    assert r.results[0].verdict == "rejected"


def test_no_gain_and_bounded_proposals():
    r = run(["same", "other"], {"original": lambda c: (1, 5, 5, True),
                               "same": lambda c: (1, 5, 5, True)},
            max_alternatives=1)
    assert r.results[0].verdict == "no_material_gain"
    assert r.truncated is True


def test_incomplete_replay_cannot_be_recommended():
    def broken(case):
        if case == "edge":
            raise RuntimeError("missing evidence")
        return 1, 1, 1, True
    r = run(["broken"], {"original": lambda c: (1, 5, 5, True), "broken": broken})
    assert r.results[0].verdict == "inconclusive"
    assert len(r.results[0].measurements) == 3


def test_failed_original_can_be_revised():
    r = run(["correct"], {"original": lambda c: (0.5, 5, 5, False),
                          "correct": lambda c: (1, 5, 5, True)})
    assert r.results[0].verdict == "recommended"


def test_duplicate_replay_evidence_fails_closed():
    with pytest.raises(ValueError, match="reused"):
        revise(task(), lambda t: [], lambda *args: "same",
               lambda *args: Observation(1, 1, 1, True, "same"),
               evaluator_ref="fixed-v1")


def test_nonfinite_measurements_rejected():
    with pytest.raises(ValueError):
        Observation(float("nan"), 1, 1, True, "ref")

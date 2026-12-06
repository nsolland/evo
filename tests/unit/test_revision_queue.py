from dataclasses import replace

import pytest

from evo.revision import Alternative, CompletedTask, Observation, revise
from evo.revision_queue import RevisionQueue


def test_real_work_replay_and_persistent_report(tmp_path):
    task = CompletedTask("sum-1", "sum integers", "loop", "trace:1",
                         "outcome:1", ("small", "large"))
    inputs = {"small": tuple(range(8)), "large": tuple(range(100))}
    results = {}
    def replay(task, approach, case, trial):
        values = inputs[case]
        if approach == "loop":
            total = 0
            for v in values:
                total += v
            steps = len(values)
        elif approach == "formula":
            total = len(values) * (len(values) - 1) // 2
            steps = 3
        else:
            raise ValueError("unknown approach")
        ref = f"{approach}:{case}:{trial}"
        results[ref] = total, steps
        return ref

    def evaluate(task, case, ref):
        total, steps = results[ref]
        correct = total == sum(inputs[case])
        # Deterministic operation count; no wall-clock speed claim.
        return Observation(float(correct), steps, 0, correct, ref)

    def runner(task):
        return revise(task, lambda t: [Alternative("formula", "use series identity")],
                      replay, evaluate, evaluator_ref="sum-oracle-v1")

    path = tmp_path / "queue.sqlite"
    q = RevisionQueue(path)
    assert q.submit(task)
    assert not q.submit(task)
    with pytest.raises(ValueError):
        q.submit(replace(task, objective="different"))
    assert q.run_once(runner) == task.task_id
    saved = RevisionQueue(path).get(task.task_id)
    assert saved["status"] == "completed"
    assert saved["report"]["results"][0]["verdict"] == "recommended"
    assert saved["report"]["results"][0]["measurements"][0]["cost"] == 3
    assert RevisionQueue(path).run_once(runner) is None


def test_failure_persists_and_retry_is_explicit(tmp_path):
    q = RevisionQueue(tmp_path / "queue.sqlite")
    task = CompletedTask("t", "goal", "original", "trace", "outcome", ("case",))
    q.submit(task)
    def failure(task):
        raise RuntimeError("private diagnostic")
    assert q.run_once(failure) == "t"
    assert q.get("t") == {"status": "failed", "report": None, "error": "RuntimeError"}
    assert q.run_once(failure) is None
    assert q.retry_failed("t")
    assert q.get("t")["status"] == "pending"

"""Retrospective, evidence-driven revision of completed tasks.

Adapters must replay in isolated, side-effect-free environments. The factory
never deploys a candidate or treats a proposed hypothesis as verified evidence.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from math import isfinite
from typing import Callable, Iterable


@dataclass(frozen=True)
class CompletedTask:
    task_id: str
    objective: str
    original_approach: str
    trace_ref: str
    outcome_ref: str
    cases: tuple[str, ...]

    def __post_init__(self):
        if not all((self.task_id, self.objective, self.original_approach,
                    self.trace_ref, self.outcome_ref, self.cases)):
            raise ValueError("completed task and replay evidence required")
        if any(not c for c in self.cases) or len(set(self.cases)) != len(self.cases):
            raise ValueError("replay cases must be distinct and nonempty")


@dataclass(frozen=True)
class Alternative:
    approach: str
    hypothesis: str

    def __post_init__(self):
        if not self.approach or not self.hypothesis:
            raise ValueError("approach and hypothesis required")


@dataclass(frozen=True)
class Observation:
    quality: float
    cost: float
    duration: float
    gate_passed: bool
    evidence_ref: str

    def __post_init__(self):
        if not all(isfinite(v) and v >= 0 for v in
                   (self.quality, self.cost, self.duration)):
            raise ValueError("invalid measurement")
        if self.quality > 1 or type(self.gate_passed) is not bool or not self.evidence_ref:
            raise ValueError("invalid quality, gate or evidence")


@dataclass(frozen=True)
class Result:
    alternative: Alternative
    verdict: str
    measurements: tuple[Observation, ...]
    reason: str


@dataclass(frozen=True)
class Revision:
    task: CompletedTask
    baseline: tuple[Observation, ...]
    results: tuple[Result, ...]
    repetitions: int
    evaluator_ref: str
    truncated: bool

    def evidence(self) -> dict:
        return asdict(self)


# The replay adapter produces a reference to isolated execution evidence.
# The independently supplied evaluator measures that evidence against a fixed
# task objective and gate. Case identifiers must address frozen test fixtures.
Replay = Callable[[CompletedTask, str, str, int], str]
Evaluate = Callable[[CompletedTask, str, str], Observation]
Propose = Callable[[CompletedTask], Iterable[Alternative]]


def revise(task: CompletedTask, propose: Propose, replay: Replay,
           evaluate: Evaluate, *, evaluator_ref: str,
           max_alternatives: int = 5, repetitions: int = 3,
           min_gain: float = 0.01) -> Revision:
    """Compare bounded alternatives with a freshly replayed original approach.

    A recommendation requires no case-level quality, cost or duration
    regression, all candidate gates passing, and a material gain in at least
    one aggregate metric. Failed or incomplete runs are not evidence of gain.
    No production changes are performed. The caller owns isolation, actual
    resource budgets, evaluator independence and durable report storage.
    """
    if not evaluator_ref or max_alternatives < 1 or repetitions < 2:
        raise ValueError("fixed evaluator, positive limit and repeated trials required")
    if not isfinite(min_gain) or not 0 < min_gain <= 1:
        raise ValueError("min_gain must be in (0, 1]")

    from itertools import islice
    proposed = list(islice(propose(task), max_alternatives + 1))
    truncated = len(proposed) > max_alternatives
    alternatives = proposed[:max_alternatives]
    ids = [a.approach for a in alternatives]
    if task.original_approach in ids or len(ids) != len(set(ids)):
        raise ValueError("alternative approaches must be distinct from baseline")

    pairs = [(case, trial) for case in task.cases for trial in range(repetitions)]
    used_evidence = set()

    def measure(approach, case, trial):
        ref = replay(task, approach, case, trial)
        if not isinstance(ref, str) or not ref or ref in used_evidence:
            raise ValueError("missing or reused replay evidence")
        used_evidence.add(ref)
        observation = evaluate(task, case, ref)
        if not isinstance(observation, Observation) or observation.evidence_ref != ref:
            raise ValueError("invalid evaluator result")
        return observation

    # A failed baseline replay aborts the revision rather than manufacturing
    # a comparison. A baseline gate failure is itself a valid observation.
    baseline = tuple(measure(task.original_approach, c, i) for c, i in pairs)
    results = []
    for alternative in alternatives:
        measured = []
        try:
            for c, i in pairs:
                measured.append(measure(alternative.approach, c, i))
        except Exception as exc:
            results.append(Result(alternative, "inconclusive", tuple(measured),
                                  "incomplete replay: " + type(exc).__name__))
            continue
        observations = tuple(measured)
        if not all(o.gate_passed for o in observations):
            verdict, reason = "rejected", "candidate failed a fixed gate"
        elif any(o.quality < b.quality or o.cost > b.cost or o.duration > b.duration
                 for b, o in zip(baseline, observations)):
            verdict, reason = "rejected", "paired regression"
        else:
            q_gain = sum(o.quality - b.quality for b, o in zip(baseline, observations)) / len(pairs)
            def saving(attr):
                old = sum(getattr(b, attr) for b in baseline)
                new = sum(getattr(o, attr) for o in observations)
                return (old - new) / old if old else 0.0
            gate_gain = any(not b.gate_passed for b in baseline)
            improved = gate_gain or max(q_gain, saving("cost"), saving("duration")) >= min_gain
            verdict = "recommended" if improved else "no_material_gain"
            reason = "paired evidence supports alternative" if improved else "no material gain"
        results.append(Result(alternative, verdict, observations, reason))
    return Revision(task, baseline, tuple(results), repetitions, evaluator_ref, truncated)

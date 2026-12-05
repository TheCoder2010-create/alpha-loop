"""judge.py — evaluates artefacts and assigns quality scores."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Verdict:
    score: float          # 0.0 – 1.0
    rationale: str
    passed: bool


class Judge:
    """Scores artefacts against a rubric.

    Placeholder — logic to be implemented.
    """

    def evaluate(self, artefact: str, rubric: str) -> Verdict:
        raise NotImplementedError

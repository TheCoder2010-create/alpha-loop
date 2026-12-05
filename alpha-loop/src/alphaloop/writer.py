"""writer.py — drafts and revises text artefacts (hypotheses, reports, papers)."""
from __future__ import annotations


class Writer:
    """Generates and revises written artefacts.

    Placeholder — logic to be implemented.
    """

    def draft(self, topic: str, context: str) -> str:
        raise NotImplementedError

    def revise(self, draft: str, feedback: str) -> str:
        raise NotImplementedError

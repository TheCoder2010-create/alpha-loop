"""gates.py — pass/fail gates that guard transitions between loop stages."""
from __future__ import annotations

from typing import Callable


GateFn = Callable[[dict], bool]


def register_gate(name: str, fn: GateFn) -> None:
    """Register a named gate function.

    Placeholder — registry logic to be implemented.
    """
    raise NotImplementedError


def check_gate(name: str, state: dict) -> bool:
    """Evaluate a registered gate against the current loop state.

    Placeholder — logic to be implemented.
    """
    raise NotImplementedError

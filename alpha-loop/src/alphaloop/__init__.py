"""alpha-loop: an iterative LLM-driven research loop."""

__version__ = "0.1.0"

from alphaloop.factor import Factor, FactorResult, LookaheadGuard, SandboxRunner

__all__ = ["Factor", "FactorResult", "LookaheadGuard", "SandboxRunner"]

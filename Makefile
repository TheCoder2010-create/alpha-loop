.PHONY: install lint fmt typecheck test bench rust-build rust-test clean

# ── Python ──────────────────────────────────────────────────────────────────

install:
	python -m pip install -e ".[dev]"

lint:
	ruff check src tests

fmt:
	ruff format src tests

typecheck:
	mypy src

test:
	pytest tests/ -v

# ── Rust ────────────────────────────────────────────────────────────────────

rust-build:
	cargo build --manifest-path rust/Cargo.toml

rust-test:
	cargo test --manifest-path rust/Cargo.toml

# ── Benchmarks ──────────────────────────────────────────────────────────────

bench:
	pytest bench/ -v --tb=short

# ── Cleanup ─────────────────────────────────────────────────────────────────

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
	cargo clean --manifest-path rust/Cargo.toml 2>/dev/null || true

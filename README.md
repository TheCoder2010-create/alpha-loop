# alpha-loop

An iterative LLM-driven research loop.

## Layout

```
alpha-loop/
├── src/alphaloop/        # core Python package
│   ├── factor.py         # problem decomposition
│   ├── llm.py            # LLM client wrapper
│   ├── writer.py         # artefact drafting & revision
│   ├── judge.py          # quality evaluation
│   ├── idea_gen.py       # hypothesis / idea generation
│   ├── kb.py             # knowledge base
│   ├── inner_loop.py     # fast per-step refinement cycle
│   ├── outer_loop.py     # slow epoch-level strategy loop
│   └── gates.py          # stage-transition pass/fail gates
├── rust/                 # Rust workspace (performance-critical components)
├── bench/                # benchmarks
├── experiments/          # ad-hoc experiment scripts & notebooks
├── tests/                # pytest test suite
├── docs/                 # project documentation
├── paper/                # paper / manuscript drafts
├── Makefile
└── pyproject.toml
```

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
make install
make test
```

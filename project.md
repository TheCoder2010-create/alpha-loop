# alpha-loop: Project Overview

**One line:** a test bench that checks whether a self-improving AI that invents trading signals is finding real patterns or just getting lucky.

Status (December 2026): early build. The sandbox, the Rust evaluator, and the LLM client are done. The benchmark, the AI loops, and the experiments are not built yet. No results exist yet.

---

## 1. The problem we are solving

### What is a trading signal?
A trading signal is a small piece of code. It looks at past prices and volume and gives each stock a score: "likely to go up" or "likely to go down". Quant researchers build many of these.

### What recent research tries
The QuantAgent paper (arXiv 2402.03755) uses AI to invent signals automatically:

- A **Writer** AI writes signal code from a trading idea.
- A **Judge** AI reviews it and gives advice. The Writer fixes it and tries again (the *inner loop*).
- The final signal is tested on price data, and the result goes into a **knowledge base**. Later attempts read from it, so the system learns over time (the *outer loop*).

### The gap
The paper never proves the AI found *real* signals. On real market data you never know the right answer, and there is a trap:

> If you test hundreds of random signals, some will look great purely by luck.

A system that keeps the "best-looking" signals and learns from them can fill its knowledge base with lucky noise and believe it is improving. The paper also:

- does not describe controls for data leakage (using future information),
- does not describe trading costs or execution delay,
- uses an AI to judge another AI's work without checking if the judge is right,
- shows gains that are hard to see in its own figures, from a single run.

### The question we answer
> Do self-improving AI signal miners find real signals, or only survivors of luck? And does an honest gate fix it?

---

## 2. What we are making (the solution)

Two things: a **fair test** and a **better method**.

### A. A fair test (the benchmark)
A synthetic (fake) market where **we plant a few real patterns and leave everything else as random noise**. Because we planted them, we know the right answer. We can measure:

- **Recall:** how many of the planted patterns the AI found.
- **False discovery rate:** how many "signals" it accepted that are really noise.

### B. A better method (the gated loop)
The paper's two loops, plus honesty checks before anything enters the knowledge base:

1. **Attempt ledger.** Count every try, including failures. Luck corrections use the total number of tries, not just the winners.
2. **Admission gate.** A signal enters the knowledge base only if it passes:
   - a false-discovery correction (Benjamini-Hochberg) across all attempts,
   - a check on separate validation data with the same sign,
   - a novelty check (not a copy of an existing signal),
   - sane turnover and data-quality limits.
3. **Sealed test period.** A final slice of data that is read once, at the end, by a script only. The AI loop never sees it.
4. **Judge calibration.** Compare the Judge's scores with real outcomes to see if the Judge can be trusted.

### C. A controlled experiment
Four setups, run with several random seeds each:

| Setup | Inner loop (Writer + Judge) | Outer loop (knowledge base) |
|---|---|---|
| A | off | off |
| B | on | off |
| C | off | on |
| D | on | on |

Each runs with the paper-style admission rule and with the gate. We report mean and spread, not a single run.

---

## 3. How it works (data flow)

```
Idea  ->  Writer (LLM)  ->  factor code
                              |
                         Sandbox (safe run, no network, lookahead check)
                              |
                         Cheap filter (does it run? valid output?)
                              |
                         Judge (different LLM) -> score + advice -> Writer retries
                              |
                         qfactor (Rust): IC, t-stats, turnover, decay
                              |
                         Attempt ledger (every try is recorded)
                              |
                         Gate -> admit?  -> Knowledge base -> helps future ideas
                              |
                         Sealed test (once, at the end)
```

### Who does what

| Part | Language | Job |
|---|---|---|
| Sandbox and lookahead guard | Python | Run AI-written code safely, catch future-peeking |
| `qfactor` evaluator | Rust | Fast, deterministic scoring that does not depend on any AI |
| LLM client | Python | Talk to Nebius Token Factory (OpenAI-compatible), with retries, caching, token counts |
| Writer, Judge, ideas, loops, knowledge base, gate | Python | The paper's method plus our checks |
| Benchmark market | Python | Planted-signal data with hidden truth |
| Experiment runner | Python | Runs the four setups across seeds and writes the results |

Why Rust for the evaluator: the scoring is the part that must be correct and must not depend on an AI. It also runs fast, which matters when thousands of signals are tested.

---

## 4. What is built so far

| Piece | State |
|---|---|
| Repo scaffold (Python 3.11 package, Rust workspace) | Done |
| Factor sandbox and lookahead guard | Done, 18 tests |
| `qfactor` Rust evaluator (IC, rank IC, turnover, decay, splits, test-period guard) | Done, 12 tests |
| Nebius LLM client with cache, retry, token counting, fake client | Done, 37 tests |
| Writer, Judge, ideas, knowledge base, loops, gate | Stubs only |
| Benchmark market and ground truth | Not started |
| Experiments | Not started |

68 tests pass in total.

### Known issues to fix first (the "hardening" step)
- The purge gap between train and validation data is shorter than the longest forward-return horizon, which can leak information.
- T-statistics for multi-day horizons are too optimistic because the returns overlap. They need Newey-West errors.
- The split is a single split, not true walk-forward folds.
- The sealed test period is only protected by a flag and a log, not by access control.
- The sandbox blocks accidents, not determined escape. It must also scrub the API key from the child environment and block file reads.
- The lookahead guard should use several random cut points, not one.

---

## 5. Plan

| Step | What | Output |
|---|---|---|
| 4b | Harden the evaluator and sandbox | Noise false-positive rate near 5% |
| 5 | Planted-signal benchmark and `true_edge` ground truth | Benchmark with oracle signals |
| 6 | Naive baseline with no LLM | How many fake signals a simple rule lets in, and how many survive the gate |
| 7 | Writer, Judge, ideas, inner loop | Working inner loop |
| 8 | Knowledge base and outer loop | Working outer loop (paper-style rule) |
| 9 | Attempt ledger and gate | Honest admission |
| 10 | Ablation runner | Full experiment |

An analysis plan (what we measure and what counts as success) is written and committed **before** the full experiment is run.

---

## 6. What success looks like

- **Primary:** recall and false discovery rate for each setup, with and without the gate, across at least 3 seeds.
- **Secondary:** judge calibration, sealed-test agreement, token cost, run time.

### How to read the results

| What we see | What it means |
|---|---|
| Recall up, false discoveries flat or down | The loop is genuinely improving the agent |
| Recall up, false discoveries up | The agent is getting better at fooling the checks |
| Ungated: many false discoveries. Gated: few | The main finding: self-improvement without a gate collects lucky signals |
| Judge scores do not match real outcomes | The inner loop follows opinion, not evidence |
| All setups about equal | The Writer model is the limit, or the benchmark is too easy or too hard |

A null or negative result is still a result and will be reported as it is.

---

## 7. What this project is NOT

- It is **not** a trading system and is **not** financial advice.
- It does **not** try to find a profitable strategy. The data is synthetic.
- Results on synthetic data say nothing about real-market profit.
- Real data (if added at the end) is a process check only, with its own limits: survivorship bias, vendor terms, and no known ground truth.

---

## 8. Deliverables

1. Open-source repo with the benchmark, code, and a reproducible `make` run.
2. A short report (6 to 8 pages): problem, method, benchmark, results, limits.
3. A short public post with the key figure.

## 9. Main risks

| Risk | Plan |
|---|---|
| Writer model is too weak, so most code fails | Check sandbox success rate in a pilot run, and improve prompts before scaling |
| The AI learns to game the evaluator | Keep a sealed test and a hidden second benchmark for final numbers |
| Judge learns what the Writer likes, not what works | Measure judge calibration |
| The AI memorizes the benchmark generator | Randomize planted parameters per seed |
| Cost of many LLM calls | Cache, use a cheap filter before the Judge, start with a small pilot |
| Windows process start is slow | Use a worker pool if the pilot is too slow |

## 10. Key terms

- **Signal / factor:** code that scores stocks from past data.
- **IC (information coefficient):** correlation between today's signal and future returns. Higher means more predictive.
- **Backtest:** testing a signal on past data.
- **Lookahead:** accidentally using future data. It makes results look better than they could ever be.
- **False discovery:** accepting a signal that is really noise.
- **FDR (false discovery rate) correction:** a statistical rule that limits how many accepted signals are likely noise when many are tested.
- **Knowledge base:** the notebook of past signals and feedback that the Writer reads.
- **Sealed test:** held-out data that is checked once at the end.

## 11. References

- Wang, Yuan, Ni, Guo. *QuantAgent: Seeking Holy Grail in Trading by Self-Improving Large Language Model.* arXiv:2402.03755, February 2024.
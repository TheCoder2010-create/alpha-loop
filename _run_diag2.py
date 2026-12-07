"""Run diagnose_baseline_2 — full experiment."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

if __name__ == "__main__":
    import sys as _sys
    _sys.argv = [
        "diagnose_baseline_2",
        "--ta-seeds", "10",
        "--ta-noise", "250",
        "--tb-sims", "2000",
        "--tc-seeds", "5",
        "--tc-noise", "50",
        "--td-seeds", "5",
        "--td-per-fam", "60",
        "--workers", "2",
    ]
    from experiments.diagnose_baseline_2 import main
    main()

"""Run Test B only — autocorrelated null signals, 2000 sims."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

if __name__ == "__main__":
    from experiments.diagnose_baseline_2 import test_b_autocorr_null
    result = test_b_autocorr_null(n_sims=2000)
    print("\nVerdict:", result["verdict"])

"""Run the full diagnosis experiment and write all output."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

if __name__ == "__main__":
    import io, os

    # Tee stdout to both console and a log file
    log_path = Path("D:/diag_run.txt")
    log_fh = open(log_path, "w", encoding="utf-8")

    class _Tee:
        def __init__(self, *streams):
            self.streams = streams
        def write(self, data):
            for s in self.streams:
                s.write(data)
                s.flush()
        def flush(self):
            for s in self.streams:
                s.flush()

    sys.stdout = _Tee(sys.__stdout__, log_fh)
    sys.stderr = _Tee(sys.__stderr__, log_fh)

    from experiments.diagnose_baseline import (
        test1_alignment,
        test2_null_calibration,
        test3_relabelling,
        test4_scale,
        write_report,
        RESULTS_DIR,
    )
    import json, math

    print("=" * 60)
    print("Full Baseline Diagnosis")
    print("=" * 60)

    t1 = test1_alignment()
    t2 = test2_null_calibration(n_trials=1000)
    t3 = test3_relabelling(n_seeds=5, n_noise=50)
    t4 = test4_scale(n_seeds=10, n_noise=200, max_workers=2)

    out = write_report(t1, t2, t3, t4)
    print(f"\nMarkdown report: {out}")

    json_out = RESULTS_DIR / "diagnosis.json"
    json_out.write_text(json.dumps(
        {"test1": t1, "test2": t2, "test3": t3, "test4": t4},
        indent=2,
        default=lambda x: None if isinstance(x, float) and math.isnan(x) else
                          x if isinstance(x, (int, float)) else str(x),
    ))
    print(f"JSON data:       {json_out}")
    print("\n=== DONE ===")
    log_fh.close()
    print(f"Full log at: {log_path}", file=sys.__stdout__)

"""
test_signal_extraction.py
-------------------------
Quick standalone test: runs only Stage 7 (signal extraction) on the
STMaps already saved in outputs/stmaps/.  This avoids re-running the
full video pipeline (Stages 1–6).
"""

from pathlib import Path
from src.signal_extraction import process_all_stmaps

BASE_DIR         = Path(__file__).parent.resolve()
STMAPS_DIR       = BASE_DIR / "outputs" / "stmaps"
SIGNALS_DIR      = BASE_DIR / "outputs" / "signals"
SIGNAL_PLOTS_DIR = BASE_DIR / "outputs" / "signal_plots"


def main():
    print("=" * 56)
    print("  STAGE 7 — SIGNAL EXTRACTION (standalone test)")
    print("=" * 56)

    summary = process_all_stmaps(
        stmap_dir=STMAPS_DIR,
        signal_dir=SIGNALS_DIR,
        plot_dir=SIGNAL_PLOTS_DIR,
    )

    print("\n========== SIGNAL EXTRACTION SUMMARY ==========")
    print(f"Total STMap Files    : {summary['total_files']}")
    print(f"Successful Signals   : {summary['successful']}")
    print(f"Failed Extractions   : {summary['failed']}")
    if summary["failed_files"]:
        print(f"Failed Files         : {summary['failed_files']}")
    print("================================================\n")

    # ── Post-extraction reload validation ──
    import numpy as np

    print("========== RELOAD VALIDATION ==========")
    signal_files = sorted(SIGNALS_DIR.glob("*_signal_*.npy"))
    print(f"Signal files found   : {len(signal_files)}\n")

    all_ok = True
    for sf in signal_files:
        sig = np.load(str(sf))
        shape_ok = sig.shape == (224,)
        nan_ok   = not np.isnan(sig).any()
        inf_ok   = not np.isinf(sig).any()
        var_ok   = np.var(sig) > 0
        status   = "PASS" if (shape_ok and nan_ok and inf_ok and var_ok) else "FAIL"
        if status == "FAIL":
            all_ok = False
        print(
            f"  {sf.name:30s}  shape={sig.shape}  "
            f"min={sig.min():+.4f}  max={sig.max():+.4f}  "
            f"mean={sig.mean():+.4f}  std={sig.std():.4f}  [{status}]"
        )

    print()
    if all_ok:
        print("[Stage 7 complete] All signals validated successfully.")
    else:
        print("[WARNING] Some signals failed validation — review above.")

    print("\nSTOPPING — Stage 8 not yet implemented.")


if __name__ == "__main__":
    main()

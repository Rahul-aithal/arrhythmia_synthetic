"""Run all pipeline steps in order."""
import subprocess, sys
from pathlib import Path
BASE_DIR = Path(__file__).parent

STEPS = [
    ("step1_download.py",       "Check dataset files"),
    ("step2_preprocess.py",     "Preprocess Kaggle CSV"),
    ("step3_train_gan.py",      "Train Conditional WGAN-GP"),
    ("step4_generate.py",       "Generate synthetic ECG"),
    ("step5_train_verifier.py", "Train verifier CNN"),
    ("step6_verify.py",         "Verify synthetic samples"),
    ("step7_export.py",         "Export final dataset"),
]

def run_step(script, desc):
    print(f"\n{'═'*62}")
    print(f"  {desc}")
    print(f"  Script: {script}")
    print(f"{'═'*62}")
    r = subprocess.run([sys.executable, str(BASE_DIR/script)], cwd=str(BASE_DIR))
    if r.returncode != 0:
        print(f"\n  ✗ {script} failed. Continue? [y/N]: ", end="")
        if input().strip().lower() != 'y':
            sys.exit(1)
    else:
        print(f"  ✓ {script} complete.")

if __name__ == "__main__":
    print("\n" + "="*62)
    print("  ARRHYTHMIA SYNTH — Full Pipeline")
    print("  Dataset: Kaggle ECG Heartbeat (~500MB)")
    print("="*62)
    for script, desc in STEPS:
        run_step(script, desc)
    print("\n" + "="*62)
    print("  ✓ All steps complete!")
    print("  Run: uvicorn serve:app --host 0.0.0.0 --port 8000")
    print("="*62)

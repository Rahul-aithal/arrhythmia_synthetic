# Synthetic Arrhythmia ECG Data Generation Using Deep Learning

## Quick Start
```bash
python -m venv venv
venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

## Dataset
Download from: https://www.kaggle.com/datasets/shayanfazeli/heartbeat
Place `mitbih_train.csv` and `mitbih_test.csv` in `data/kaggle/`

## Run Pipeline
```bash
python run_all.py
```

## API
```bash
uvicorn serve:app --host 0.0.0.0 --port 8000
# Open: http://localhost:8000/docs
```

## CLI
```bash
python generate_cli.py --class_id 2 --num_samples 100
```

## Pipeline Steps
1. step1_download.py — Check dataset files
2. step2_preprocess.py — Load + normalise CSV
3. step3_train_gan.py — Train Conditional WGAN-GP (GPU, ~2hrs)
4. step4_generate.py — Generate 5000 synthetic samples
5. step5_train_verifier.py — Train 1D-CNN verifier on real data
6. step6_verify.py — Filter by confidence threshold
7. step7_export.py — Export CSV + comparison plots

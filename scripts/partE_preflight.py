
import json
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

MODEL_FILES = [
    "models/eta_pipeline.joblib",
    "models/cancel_pipeline.joblib",
]

print("\n========== PART E PREFLIGHT ==========")

# 1. Inspect datasets
for filename in ["data/train.csv", "data/test.csv"]:
    path = ROOT / filename
    print(f"\n{filename}")

    if path.exists():
        df = pd.read_csv(path)
        print("Shape:", df.shape)
        print("Columns:", list(df.columns))
        print("Missing values:", int(df.isna().sum().sum()))
    else:
        print("FILE NOT FOUND")

# 2. Inspect saved pipelines
for filename in MODEL_FILES:
    path = ROOT / filename

    print(f"\n========== {filename} ==========")

    if not path.exists():
        print("MODEL NOT FOUND")
        continue

    print("Size (MB):", round(path.stat().st_size / (1024 * 1024), 3))

    try:
        pipeline = joblib.load(path)

        if hasattr(pipeline, "named_steps"):
            print("Pipeline steps:", list(pipeline.named_steps.keys()))
            first_name = list(pipeline.named_steps.keys())[0]
            first_step = pipeline.named_steps[first_name]

            print("First step:", first_name)
            print("First step type:", type(first_step).__name__)

            if hasattr(first_step, "func"):
                print("First step function:", first_step.func)
                print("Function arguments:", first_step.kw_args)

        else:
            print("Not a standard sklearn pipeline.")
            print("Object type:", type(pipeline).__name__)

    except Exception as error:
        print("LOAD ERROR:", repr(error))

# 3. Inspect cancellation threshold
threshold_path = ROOT / "models/cancel_threshold.json"

print("\n========== CANCELLATION THRESHOLD ==========")

if threshold_path.exists():
    print(json.dumps(
        json.loads(threshold_path.read_text(encoding="utf-8")),
        indent=2
    ))
else:
    print("Threshold file not found.")

print("\n========== PREFLIGHT COMPLETE ==========")

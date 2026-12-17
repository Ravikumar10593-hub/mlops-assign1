"""Send realistic traffic to the API (for monitoring demos / dashboards).

    python scripts/generate_traffic.py --url http://localhost:8000 --n 300

Samples rows from the cleaned dataset, adds noise, and mixes in a few invalid
requests so error panels have data.
"""
import argparse
import random
import sys
import time
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from heartrisk import config  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--delay", type=float, default=0.05)
    parser.add_argument("--invalid-share", type=float, default=0.05)
    args = parser.parse_args()

    df = pd.read_csv(config.CLEAN_CSV)[config.INPUT_FEATURES]
    ok = errors = 0
    for i in range(args.n):
        row = df.sample(1).iloc[0].to_dict()
        rec = {k: (None if pd.isna(v) else v) for k, v in row.items()}
        for k in ("cp", "sex", "fbs", "restecg", "exang", "slope", "ca", "thal"):
            if rec[k] is not None:
                rec[k] = int(rec[k])
        rec["age"] = round(rec["age"] + random.gauss(0, 2), 1)
        if random.random() < args.invalid_share:
            rec["cp"] = 9
        r = requests.post(f"{args.url}/predict", json=rec, timeout=10)
        ok += r.ok
        errors += not r.ok
        if i % 50 == 0:
            print(f"[{i}] status={r.status_code} body={r.text[:120]}")
        time.sleep(args.delay)
    print(f"done: {ok} ok, {errors} rejected")


if __name__ == "__main__":
    main()

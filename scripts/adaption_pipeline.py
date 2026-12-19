"""Adaption platform pipeline for DocuMind AI.

Steps (all real SDK calls, driven by ADAPTION_API_KEY):
  1. upload train.jsonl as a raw prompt/completion dataset
  2. run Adaptive Data (Forge/Blueprint/Expand policies) on it
  3. launch an AutoScientist run on the adapted dataset
  4. poll status, record run ID + best_win_rate
  5. download the trained model

Usage:
  set ADAPTION_API_KEY=pt_live_...
  python scripts/adaption_pipeline.py --stage all
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

STATE_PATH = Path("artifacts/adaption_state.json")


def load_state() -> dict:
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text())
    return {}


def save_state(state: dict) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2))


def wait_dataset(client, dataset_id: str, timeout: int = 3600) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout:
        ds = client.datasets.get(dataset_id)
        status = getattr(ds, "status", None) or (ds.get("status") if isinstance(ds, dict) else None)
        print(f"  dataset {dataset_id} status={status}")
        if status in ("completed", "succeeded", "ready", "failed", "error"):
            return ds if isinstance(ds, dict) else ds.model_dump() if hasattr(ds, "model_dump") else {"raw": str(ds)}
        time.sleep(30)
    raise TimeoutError(f"dataset {dataset_id} not ready")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["upload", "adapt", "autoscientist", "poll", "download", "all"],
                    default="all")
    ap.add_argument("--data", default="data/train.jsonl")
    ap.add_argument("--max-iterations", type=int, default=2)
    ap.add_argument("--target-win-rate", type=float, default=0.7)
    args = ap.parse_args()

    if not os.environ.get("ADAPTION_API_KEY"):
        sys.exit("ADAPTION_API_KEY not set. Create one at https://adaptionlabs.ai/app -> Settings -> API keys")

    from adaption import Adaption
    client = Adaption()
    state = load_state()

    # ---------- 1. upload ----------
    if args.stage in ("upload", "all") or "dataset_id" not in state:
        print("Uploading training data to Adaption...")
        ds = client.datasets.upload_file(
            args.data,
            processing_mode="raw",
            column_mapping={"prompt": "prompt", "completion": "completion"},
        )
        dataset_id = ds.dataset_id if hasattr(ds, "dataset_id") else ds["dataset_id"]
        state["dataset_id"] = dataset_id
        save_state(state)
        print(f"dataset_id={dataset_id}")

    dataset_id = state["dataset_id"]

    if args.stage in ("adapt", "all") and "adapted_dataset_id" not in state:
        print("Running Adaptive Data (adapt)...")
        res = client.datasets.adapt(dataset_id)
        print("adapt response:", res)
        # adapt may return a new dataset id or a job; handle both
        new_id = getattr(res, "dataset_id", None) or (res.get("dataset_id") if isinstance(res, dict) else None)
        state["adapted_dataset_id"] = new_id or dataset_id
        save_state(state)

    adapted_id = state.get("adapted_dataset_id", dataset_id)

    if args.stage in ("autoscientist", "all") and "run_id" not in state:
        print("Creating AutoScientist run...")
        run = client.autoscientist.create(
            dataset_id=adapted_id,
            max_iterations=args.max_iterations,
            target_win_rate=args.target_win_rate,
        )
        run_id = run.id if hasattr(run, "id") else run["id"]
        state["run_id"] = run_id
        save_state(state)
        print(f"run_id={run_id}")

    if args.stage in ("poll", "all") and "run_id" in state:
        print("Polling AutoScientist run...")
        t0 = time.time()
        while time.time() - t0 < 6 * 3600:
            run = client.autoscientist.get(state["run_id"])
            status = getattr(run, "status", None) or run.get("status")
            print(f"  run status={status}")
            if status in ("succeeded", "failed", "cancelled", "completed"):
                state["run_status"] = status
                state["run"] = run.model_dump() if hasattr(run, "model_dump") else str(run)
                save_state(state)
                break
            time.sleep(60)

    if args.stage in ("download", "all") and state.get("run_id"):
        print("Downloading trained model...")
        try:
            out = client.autoscientist.download(state["run_id"], "artifacts/adaption_model")
            print("download result:", out)
            state["model_download"] = str(out)
            save_state(state)
        except Exception as e:
            print(f"download failed (may need manual step): {e}")

    print(json.dumps(state, indent=2))


if __name__ == "__main__":
    main()

"""Train and evaluate standard FM on AD3 internal coordinates with Dopri5."""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from Tests.molecule_benchmark import benchmark_molecule_ad3

CHECKPOINT = "checkpoints/benchmark_molecule_standard_internal.pth"
RESULTS = "logs/ad3_internal_fm_falcon_results.json"


def main():
    print("Training standard FM (internal coords, Dopri5)...")
    metrics = benchmark_molecule_ad3(
        model_type="mlp",
        use_sobolev=False,
        feature_mode="internal",
        graph_type="bond",
        balanced_models=True,
        dataset_size=16384,
        num_epochs=1000,
        batch_size=1024,
        num_steps=10,
        max_frames=8192,
        falcon_metrics=True,
        snis=True,
        snis_seed=0,
        temperature_k=310.0,
        checkpoint_path=CHECKPOINT,
    )

    result = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config": {
            "model_type": "mlp",
            "feature_mode": "internal",
            "ode_method": "dopri5",
            "rtol": 1e-5,
            "atol": 1e-5,
            "dataset_size": 16384,
            "num_epochs": 1000,
            "batch_size": 1024,
            "test_samples": 10000,
            "checkpoint": CHECKPOINT,
        },
        "metrics": metrics,
    }
    with open(RESULTS, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, default=str)

    print("\n=== FINAL METRICS ===")
    for key, value in metrics.items():
        print(f"{key}: {value}")
    print(f"Saved to {RESULTS}")


if __name__ == "__main__":
    main()

"""Train and evaluate large FNO1d on AD3: standard FM vs spectral FM (bond Laplacian)."""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from Tests.molecule_benchmark import benchmark_molecule_ad3

# Larger than balanced ~138k: ~624k parameters
FNO_WIDTH = 48
FNO_LAYERS = 4
FNO_MODES = 66
NUM_EPOCHS = 2000
DATASET_SIZE = 16384
BATCH_SIZE = 1024


def _run(tag: str, use_sobolev: bool, from_checkpoint: bool = False) -> dict:
    checkpoint = f"checkpoints/benchmark_molecule_{tag}_fno1d_bond_large.pth"
    print(f"\n{'='*60}\n{tag.upper()} FM — FNO1d (bond graph, {NUM_EPOCHS} epochs)\n{'='*60}")
    return benchmark_molecule_ad3(
        model_type="fno1d",
        use_sobolev=use_sobolev,
        feature_mode="com_relative",
        graph_type="bond",
        balanced_models=False,
        fno_width=FNO_WIDTH,
        fno_layers=FNO_LAYERS,
        fno_modes=FNO_MODES,
        spectral_loss_modes=66,
        alpha=-1.0,
        beta=2.0,
        nu=3.0,
        tau=2.0,
        dataset_size=DATASET_SIZE,
        num_epochs=NUM_EPOCHS,
        batch_size=BATCH_SIZE,
        max_frames=8192,
        num_steps=10,
        falcon_metrics=True,
        snis=False,  # log-prob currently MLP-only
        checkpoint_path=checkpoint,
        from_checkpoint=from_checkpoint,
    )


def main():
    import sys

    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    results = {}

    if mode in ("all", "standard"):
        results["standard"] = _run("standard", use_sobolev=False)
    if mode in ("all", "standard_eval"):
        results["standard"] = _run("standard", use_sobolev=False, from_checkpoint=True)
    if mode in ("all", "spectral"):
        results["spectral"] = _run("sobolev", use_sobolev=True)
    if mode in ("all", "spectral_eval"):
        results["spectral"] = _run("sobolev", use_sobolev=True, from_checkpoint=True)

    out = "logs/ad3_fno1d_bond_standard_vs_spectral.json"
    existing = {}
    if os.path.isfile(out):
        with open(out, encoding="utf-8") as handle:
            existing = json.load(handle).get("results", {})
    existing.update(results)

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config": {
            "model_type": "fno1d",
            "feature_mode": "com_relative",
            "graph_type": "bond",
            "fno_width": FNO_WIDTH,
            "fno_layers": FNO_LAYERS,
            "fno_modes": FNO_MODES,
            "num_epochs": NUM_EPOCHS,
            "dataset_size": DATASET_SIZE,
            "batch_size": BATCH_SIZE,
            "ode_method": "dopri5",
            "falcon_metrics": True,
            "snis": False,
        },
        "results": existing,
    }
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=str)

    print("\n=== SUMMARY ===")
    for name, metrics in existing.items():
        print(f"\n{name}:")
        for key in ("w2_euclidean", "t_w2_raw", "e_w2_raw"):
            if key in metrics:
                print(f"  {key}: {metrics[key]:.4f}")
        if "rmsd" in metrics:
            print(f"  rmsd_mean_nm: {metrics['rmsd']['mean']:.4f}")
        if "w2_sobolev" in metrics:
            print(f"  w2_sobolev: {metrics['w2_sobolev']:.4f}")
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()

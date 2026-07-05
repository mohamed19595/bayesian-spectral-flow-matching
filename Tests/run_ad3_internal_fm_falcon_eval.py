"""Evaluate internal-coord FM checkpoint with Dopri5 + FALCON metrics."""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import torch

import Dataset.molecule_graph as molecule_graph
from Dataset import internal_coords
from Flows.trainer import Trainer
from Tests.metrics import rmsd_distribution, wasserstein_distance
from Tests.molecule_benchmark import _evaluate_falcon_metrics, _positions_from_features

CHECKPOINT = os.environ.get(
    "AD3_INTERNAL_CHECKPOINT",
    "checkpoints/benchmark_molecule_standard_internal.pth",
)
TEST_SAMPLES = 10_000
LOGPROB_BATCH_SIZE = 32


def main():
    pdb_path = molecule_graph.DEFAULT_TRAIN_PDB
    state_dim = internal_coords.STATE_DIM_INTERNAL
    feature_mode = "internal"

    train_sampler = molecule_graph.AD3TrajectorySampler(
        npz_path=molecule_graph.DEFAULT_TRAIN_NPZ,
        pdb_path=pdb_path,
        feature_mode=feature_mode,
        max_frames=8192,
    )
    eval_sampler = molecule_graph.AD3TrajectorySampler(
        npz_path=molecule_graph.DEFAULT_TEST_NPZ,
        pdb_path=pdb_path,
        feature_mode=feature_mode,
        max_frames=8192,
        seed=1,
    )

    def target_sampler(num_samples, output_dim, device):
        return train_sampler(num_samples, output_dim, device)

    def source_sampler(num_samples, output_dim, device):
        return internal_coords.sample_uniform_torsions(num_samples, device)

    print(f"Loading {CHECKPOINT}")
    trainer = Trainer.from_checkpoint(
        CHECKPOINT,
        target_sampler=target_sampler,
        source_sampler=source_sampler,
    )

    print(f"Dopri5 SNIS inference: {TEST_SAMPLES} samples, batch={LOGPROB_BATCH_SIZE}")
    chunks_x, chunks_logp = [], []
    for start in range(0, TEST_SAMPLES, LOGPROB_BATCH_SIZE):
        n = min(LOGPROB_BATCH_SIZE, TEST_SAMPLES - start)
        x1, log_p, _ = trainer.infer_with_logprob(num_samples=n)
        chunks_x.append(x1.detach())
        chunks_logp.append(log_p.detach())
        done = start + n
        if done % 256 == 0 or done == TEST_SAMPLES:
            print(f"  generated {done}/{TEST_SAMPLES}")

    x_generated = torch.cat(chunks_x, dim=0)
    log_p_gen = torch.cat(chunks_logp, dim=0).cpu().numpy()

    x_true = eval_sampler(TEST_SAMPLES, state_dim, trainer.flow_config.device)
    x_gen_np = x_generated.cpu().numpy()
    x_true_np = x_true.detach().cpu().numpy()

    w2_eucl = wasserstein_distance(x_true_np, x_gen_np)
    print(f"Torsion-space W2: {w2_eucl:.4f}")

    pos_gen = _positions_from_features(x_gen_np, feature_mode, pdb_path)
    pos_true = _positions_from_features(x_true_np, feature_mode, pdb_path)
    n = min(512, pos_gen.shape[0])
    rmsd_stats = rmsd_distribution(
        pos_gen[:n].reshape(n, -1),
        pos_true[:n].reshape(n, -1),
        n_atoms=molecule_graph.N_ATOMS_AD3,
    )
    print(f"COM-aligned RMSD (nm): mean={rmsd_stats['mean']:.4f}")

    print("FALCON metrics...")
    falcon = _evaluate_falcon_metrics(
        x_gen_np,
        x_true_np,
        pdb_path=pdb_path,
        feature_mode=feature_mode,
        log_p_gen=log_p_gen,
        snis=True,
    )

    metrics = {"w2_torsion": w2_eucl, "rmsd": rmsd_stats, **falcon}
    result = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config": {
            "feature_mode": "internal",
            "ode_method": "dopri5",
            "state_dim": state_dim,
            "test_samples": TEST_SAMPLES,
            "checkpoint": CHECKPOINT,
        },
        "metrics": metrics,
    }

    out = "logs/ad3_internal_fm_falcon_results.json"
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, default=str)

    print("\n=== FINAL METRICS ===")
    for k, v in metrics.items():
        print(f"{k}: {v}")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()

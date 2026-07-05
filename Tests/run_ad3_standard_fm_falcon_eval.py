"""Evaluate saved standard FM checkpoint with FALCON metrics (batched SNIS on CPU)."""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import torch

import Dataset.molecule_graph as molecule_graph
from Flows.trainer import Trainer
from Tests.metrics import rmsd_distribution, wasserstein_distance
from Tests.molecule_benchmark import _evaluate_falcon_metrics

CHECKPOINT = os.environ.get(
    "AD3_FM_CHECKPOINT", "checkpoints/benchmark_molecule_standard_1000ep.pth"
)
TEST_SAMPLES = 10_000
SNIS_BATCH_SIZE = 128
LOGPROB_BATCH_SIZE = 64


def batched_infer_with_logprob(trainer, num_samples: int, batch_size: int):
    chunks_x, chunks_logp = [], []
    for start in range(0, num_samples, batch_size):
        n = min(batch_size, num_samples - start)
        x1, log_p, _ = trainer.infer_with_logprob(num_samples=n)
        chunks_x.append(x1.detach())
        chunks_logp.append(log_p.detach())
        done = start + n
        if done % 512 == 0 or done == num_samples:
            print(f"  generated {done}/{num_samples} samples with log-prob")
    return torch.cat(chunks_x, dim=0), torch.cat(chunks_logp, dim=0)


def _rmsd_on_subset(x_gen_np, x_true_np, n_atoms: int, max_samples: int = 512):
    """RMSD is O(n*m); subsample for large FALCON eval sets."""
    n = min(max_samples, x_gen_np.shape[0], x_true_np.shape[0])
    if n < x_gen_np.shape[0] or n < x_true_np.shape[0]:
        print(f"RMSD: subsampling {n} generated / {n} true conformers")
    return rmsd_distribution(
        x_gen_np[:n], x_true_np[:n], n_atoms=n_atoms
    )


def main():
    pdb_path = molecule_graph.DEFAULT_TRAIN_PDB
    train_npz = molecule_graph.DEFAULT_TRAIN_NPZ
    test_npz = molecule_graph.DEFAULT_TEST_NPZ

    train_sampler = molecule_graph.AD3TrajectorySampler(
        npz_path=train_npz,
        pdb_path=pdb_path,
        feature_mode="com_relative",
        max_frames=8192,
    )

    def target_sampler(num_samples, output_dim, device):
        return train_sampler(num_samples, output_dim, device)

    eval_sampler = molecule_graph.AD3TrajectorySampler(
        npz_path=test_npz,
        pdb_path=pdb_path,
        feature_mode="com_relative",
        max_frames=8192,
        seed=1,
    )

    print(f"Loading checkpoint: {CHECKPOINT}")
    trainer = Trainer.from_checkpoint(
        CHECKPOINT,
        target_sampler=target_sampler,
    )

    print(f"SNIS inference: {TEST_SAMPLES} samples, batch_size={LOGPROB_BATCH_SIZE}")
    x_generated, log_p_gen_t = batched_infer_with_logprob(
        trainer, TEST_SAMPLES, LOGPROB_BATCH_SIZE
    )
    log_p_gen = log_p_gen_t.cpu().numpy()

    x_true = eval_sampler(
        TEST_SAMPLES, molecule_graph.STATE_DIM, trainer.flow_config.device
    )
    x_gen_np = x_generated.cpu().numpy()
    x_true_np = x_true.detach().cpu().numpy()

    w2_eucl = wasserstein_distance(x_true_np, x_gen_np)
    print(f"Euclidean Wasserstein distance: {w2_eucl:.4f}")

    rmsd_stats = _rmsd_on_subset(
        x_gen_np,
        x_true_np,
        n_atoms=molecule_graph.N_ATOMS_AD3,
        max_samples=512,
    )
    print(
        f"COM-aligned RMSD (nm): mean={rmsd_stats['mean']:.4f}, "
        f"std={rmsd_stats['std']:.4f}"
    )

    print("Computing FALCON metrics (T-W2, E-W2, SNIS)...")
    falcon = _evaluate_falcon_metrics(
        x_gen_np,
        x_true_np,
        pdb_path=pdb_path,
        temperature_k=310.0,
        log_p_gen=log_p_gen,
        snis=True,
        snis_seed=0,
    )

    metrics = {
        "w2_euclidean": w2_eucl,
        "rmsd": rmsd_stats,
        **falcon,
    }

    result = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "config": {
            "model_type": "mlp",
            "use_sobolev": False,
            "graph_type": "bond",
            "dataset_size": 16384,
            "num_epochs": 1000,
            "batch_size": 1024,
            "num_steps": 10,
            "max_frames": 8192,
            "test_samples": TEST_SAMPLES,
            "falcon_metrics": True,
            "snis": True,
            "temperature_k": 310.0,
            "checkpoint": CHECKPOINT,
            "logprob_batch_size": LOGPROB_BATCH_SIZE,
        },
        "metrics": metrics,
    }

    out_json = "logs/ad3_standard_fm_falcon_results_1000ep.json"
    out_log = "logs/ad3_standard_fm_falcon_run_1000ep.log"
    with open(out_json, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, default=str)

    with open(out_log, "a", encoding="utf-8") as handle:
        handle.write("\n=== EVAL FROM CHECKPOINT ===\n")
        for key, value in metrics.items():
            handle.write(f"{key}: {value}\n")
        handle.write(f"Saved results to {out_json}\n")

    print("\n=== FINAL METRICS ===")
    for key, value in metrics.items():
        print(f"{key}: {value}")
    print(f"Saved results to {out_json}")


if __name__ == "__main__":
    main()

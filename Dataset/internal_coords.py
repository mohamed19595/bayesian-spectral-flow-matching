"""Internal (torsion) coordinates for AD3 via tree dihedrals + subtree rotation."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List, Tuple, Union

import numpy as np

from Dataset.dihedrals import compute_dihedral
from Dataset.molecule_graph import DEFAULT_TRAIN_PDB, N_ATOMS_AD3, parse_pdb_atoms

# Parent in sequential build order (atom 0 = root).
AD3_PARENT: Tuple[int, ...] = (
    -1, 0, 1, 1, 1, 4, 4, 6, 6, 8, 8, 10, 10, 10, 8, 14, 14, 16, 16, 18, 18, 18,
)

N_TORSIONS_AD3 = N_ATOMS_AD3 - 3  # 19
STATE_DIM_INTERNAL = N_TORSIONS_AD3


@lru_cache(maxsize=2)
def _adjacency_list(pdb_path: str) -> List[List[int]]:
    from Dataset.molecule_graph import infer_bonds

    positions_nm, atom_names = parse_pdb_atoms(pdb_path)
    bonds = infer_bonds(positions_nm, atom_names, pdb_path=pdb_path)
    adj = [[] for _ in range(N_ATOMS_AD3)]
    for i, j in bonds:
        adj[i].append(j)
        adj[j].append(i)
    return adj


@lru_cache(maxsize=2)
def _reference_positions(pdb_path: str) -> np.ndarray:
    positions_nm, _ = parse_pdb_atoms(pdb_path)
    return positions_nm.astype(np.float64)


@lru_cache(maxsize=2)
def _tree_dihedral_quads(pdb_path: str) -> Tuple[Tuple[int, int, int, int], ...]:
    """One independent dihedral per atom 3..21: (a, b, c, atom)."""
    adj = _adjacency_list(pdb_path)
    quads: List[Tuple[int, int, int, int]] = []

    for atom in range(3, N_ATOMS_AD3):
        b = AD3_PARENT[atom]
        c = AD3_PARENT[b]
        a = 0
        for prev in range(atom - 1, -1, -1):
            if AD3_PARENT[prev] == b and prev != atom:
                a = prev
                break
            if prev == c:
                a = prev
                break
        quads.append((a, b, c, atom))
    return tuple(quads)


def _wrap_pi(x: np.ndarray) -> np.ndarray:
    return (np.asarray(x, dtype=np.float64) + np.pi) % (2.0 * np.pi) - np.pi


def _rotation_matrix_axis(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = axis / max(np.linalg.norm(axis), 1e-12)
    x, y, z = axis
    c, s = np.cos(angle), np.sin(angle)
    return np.array(
        [
            [c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
            [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
            [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)],
        ],
        dtype=np.float64,
    )


def _moving_atoms(
    j: int,
    k: int,
    l: int,
    adjacency: List[List[int]],
) -> List[int]:
    """Atoms in the component of `l` when bond j-k is removed."""
    visited: set[int] = set()
    stack = [l]
    while stack:
        node = stack.pop()
        if node in visited:
            continue
        visited.add(node)
        for nbr in adjacency[node]:
            if (node == j and nbr == k) or (node == k and nbr == j):
                continue
            if nbr not in visited:
                stack.append(nbr)
    return list(visited)


def cartesian_to_torsions(
    positions_nm: np.ndarray,
    pdb_path: Union[str, Path] = DEFAULT_TRAIN_PDB,
) -> np.ndarray:
    pos = np.asarray(positions_nm, dtype=np.float64)
    if pos.ndim == 2:
        pos = pos[np.newaxis, ...]

    pdb = str(Path(pdb_path).resolve())
    quads = _tree_dihedral_quads(pdb)
    torsions = []
    for i, j, k, l in quads:
        ang = compute_dihedral(pos, i, j, k, l)
        torsions.append(_wrap_pi(ang))
    return np.stack(torsions, axis=-1)


def _apply_dihedral_rotation(
    coords: np.ndarray,
    quad: Tuple[int, int, int, int],
    target: float,
    adjacency: List[List[int]],
) -> None:
    i, j, k, l = quad
    current = float(compute_dihedral(coords[np.newaxis], i, j, k, l)[0])
    delta = float(_wrap_pi(np.array([target - current]))[0])
    if abs(delta) < 1e-10:
        return

    axis = coords[j] - coords[k]
    rot = _rotation_matrix_axis(axis, delta)
    pivot = coords[k]

    for idx in _moving_atoms(j, k, l, adjacency):
        vec = coords[idx] - pivot
        coords[idx] = pivot + rot @ vec


def torsions_to_cartesian(
    torsions: np.ndarray,
    template_pdb: Union[str, Path] = DEFAULT_TRAIN_PDB,
) -> np.ndarray:
    phi = np.asarray(torsions, dtype=np.float64)
    if phi.ndim == 1:
        phi = phi[np.newaxis, ...]
    if phi.shape[-1] != STATE_DIM_INTERNAL:
        raise ValueError(f"Expected {STATE_DIM_INTERNAL} torsions, got {phi.shape[-1]}")

    pdb = str(Path(template_pdb).resolve())
    ref = _reference_positions(pdb)
    quads = _tree_dihedral_quads(pdb)
    adj = _adjacency_list(pdb)

    out = np.tile(ref, (phi.shape[0], 1, 1))
    for b in range(phi.shape[0]):
        for t_idx, quad in enumerate(quads):
            _apply_dihedral_rotation(out[b], quad, float(phi[b, t_idx]), adj)
    return out


def torsions_to_features(torsions: np.ndarray) -> np.ndarray:
    t = np.asarray(torsions, dtype=np.float64)
    if t.ndim == 1:
        t = t[np.newaxis, ...]
    return _wrap_pi(t)


def features_to_positions(
    features: np.ndarray,
    template_pdb: Union[str, Path] = DEFAULT_TRAIN_PDB,
) -> np.ndarray:
    return torsions_to_cartesian(features, template_pdb=template_pdb)


def sample_uniform_torsions(num_samples: int, device):
    import torch

    return (torch.rand(num_samples, STATE_DIM_INTERNAL, device=device) * 2.0 * np.pi) - np.pi


def verify_roundtrip(pdb_path: Union[str, Path] = DEFAULT_TRAIN_PDB) -> dict:
    pdb = str(Path(pdb_path).resolve())
    pos = _reference_positions(pdb)
    tors = cartesian_to_torsions(pos, pdb_path=pdb)
    rebuilt = torsions_to_cartesian(tors, template_pdb=pdb)[0]
    t2 = cartesian_to_torsions(rebuilt, pdb_path=pdb)
    diff = rebuilt - pos
    return {
        "max_abs_diff_nm": float(np.max(np.abs(diff))),
        "rmsd_nm": float(np.sqrt(np.mean(diff ** 2))),
        "torsion_roundtrip_max": float(np.max(np.abs(_wrap_pi(tors - t2)))),
    }

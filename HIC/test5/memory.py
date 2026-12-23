"""Exact, read-only Top-1 over the Test 5 training index. No model calls."""

import argparse
from datetime import date
import json
from pathlib import Path

import numpy as np

from features import DATA, records, verify


def top1(query, origin, bank=None, vectors=None):
    """Return one qualitative note, its similarity and the size of the eligible pool.

    origin is an ISO calendar date. Ties use the original point sort order.
    Neither development scores nor tuned assignments participate in this function.
    """
    cut = date.fromisoformat(origin).isoformat()
    if bank is None:
        bank = records()
    if vectors is None:
        vectors = np.load(DATA / "memory_vectors.npy", allow_pickle=False)
    v = np.asarray(query, dtype=np.float64)
    m = np.asarray(vectors, dtype=np.float64)
    verify(v.shape == (1024,) and np.isfinite(v).all(), "Expected one finite 1024-D BGE-M3 vector")
    verify(m.shape == (len(bank), 1024), "Index and vector matrix do not align")
    norm = np.linalg.norm(v)
    verify(np.isfinite(norm) and norm > 0, "Invalid query norm")
    usable = [
        i
        for i, r in enumerate(bank)
        if r["available"] and r["target_end"] and r["available"] < cut and r["target_end"] < cut
    ]
    if not usable:
        raise ValueError("No memory had both dates strictly before this origin")
    lengths = np.linalg.norm(m, axis=1)
    verify(np.isfinite(lengths).all() and (lengths > 0).all(), "Invalid memory vector")
    scores = (m / lengths[:, None]) @ (v / norm)
    ranked = sorted(usable, key=lambda i: (-scores[i], bank[i]["id"]))
    i = ranked[0]
    return dict(
        source=bank[i],
        eligible=len(usable),
        cosine=float(scores[i]),
        runner_up=float(scores[ranked[1]]) if len(ranked) > 1 else None,
    )


def keep_revision(old_mae, new_mae):
    """Per-case best-so-far carry-forward rule, separate from full-candidate scoring."""
    if not (np.isfinite(old_mae) and np.isfinite(new_mae) and min(old_mae, new_mae) >= 0):
        raise ValueError("Expected two finite, non-negative MAEs")
    return old_mae - new_mae >= 1e-12


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "vector", type=Path, help="A .npy file with a single prediction-time BGE-M3 vector"
    )
    parser.add_argument("origin", help="Forecast origin in YYYY-MM-DD form")
    args = parser.parse_args()
    print(
        json.dumps(
            top1(np.load(args.vector, allow_pickle=False), args.origin),
            indent=2,
            ensure_ascii=False,
        )
    )

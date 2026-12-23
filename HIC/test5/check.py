"""Recompute the reported counts and numerical policy errors from the release. NumPy only."""

import csv
import hashlib
from collections import Counter, defaultdict

import numpy as np
from features import DATA, MODES, POLICIES, cohort, document, graph_for_fold, records, verify
from memory import top1


def verify_development():
    manifest = document("development.json")
    counts = defaultdict(Counter)
    lastround = defaultdict(Counter)
    baselines = defaultdict(list)
    with (DATA / "development_errors.csv").open(encoding="utf8", newline="") as f:
        for r in csv.DictReader(f):
            tag = (r["stage"], int(r["round"]))
            a, b = float(r["mae_a"]), float(r["mae_b"])
            verify(np.isfinite([a, b]).all() and min(a, b) >= 0, "Invalid paired MAE")
            flag = "improved" if a - b > 1e-12 else "worse" if b - a > 1e-12 else "tied"
            counts[tag][flag] += 1
            baselines[tag].append((r["dataset"], a))
            if tag == ("DeepSeek", 3):
                lastround[r["dataset"]][flag] += 1
    tags = {(stage, n) for stage, number in [("Luna", 5), ("DeepSeek", 4)] for n in range(number)}
    verify(set(counts) == tags and len(manifest["rounds"]) == len(tags), "Round coverage")

    def check(c, r):
        verify(
            all(c[key] == r[key] for key in ["improved", "tied", "worse"]),
            "Win / tie / loss mismatch",
        )

    print("Stage / round      better    tied   worse     better %    better or tied %")
    for r in manifest["rounds"]:
        tag = (r["stage"], r["round"])
        tags.remove(tag)
        c = counts[tag]
        check(c, r)
        verify(sum(c.values()) == 84 and r["review"] == "PASS", "Incomplete candidate")
        verify(
            sorted(baselines[tag]) == sorted(baselines[(tag[0], 0)]),
            "Baseline distribution changed",
        )
        print(
            f"{tag[0]:>8} {tag[1]:02d} {c['improved']:12} {c['tied']:7} {c['worse']:7} "
            f"{c['improved']/84:11.2%} {(c['improved']+c['tied'])/84:18.2%}"
        )
    final = counts["DeepSeek", 3]
    verify(
        final["improved"] >= 68 and final["improved"] + final["tied"] >= 76,
        "Development thresholds",
    )
    for ds, row in manifest["final_dataset"].items():
        check(lastround[ds], row)


def verify_graph():
    co = cohort()
    r = co["rows"]
    verify(
        len(r) == 750 and len({(v["dataset"], v["forecast_origin"]) for v in r}) == 419,
        "Graph cohort",
    )
    with np.load(DATA / "graph.npz", allow_pickle=False) as g:
        ids = g["graph_rows"]
        verify(g["x"].shape == (1440, 18) and g["eligible"].sum() == 750, "Graph shape")
        verify(np.array_equal(np.sort(ids), np.where(g["eligible"])[0]), "Eligible mask mismatch")
        verify(
            g["edge_index"].shape == (2, 1546) and g["edge_attr"].shape == (1546, 8), "Edge shape"
        )
        verify(not g["x"][~g["eligible"]].any(), "Masked node contains values")
        sim = co["vectors"] @ co["vectors"].T
        actual = graph_for_fold(co, dict(fit=list(range(len(r))), validation=[]), co["x"], sim)
        np.testing.assert_array_equal(ids[np.array(actual["edge_index"])], g["edge_index"])
        np.testing.assert_array_equal(actual["edge_type"], g["edge_type"])
        np.testing.assert_allclose(actual["edge_attr"], g["edge_attr"], rtol=0, atol=1e-10)
    result = document("graph_results.json")
    verify(actual["summary"] == {"time": 801, "semantic": 745}, "Relation counts")
    validations = []
    for k, fold in enumerate(co["folds"]):
        graph = graph_for_fold(co, fold, co["x"], sim)
        for s, t in zip(*graph["edge_index"], strict=True):
            a = r[graph["ids"][s]]
            b = r[graph["ids"][t]]
            verify(
                s < graph["nfit"]
                and a["target_end"]
                < a["label_available_at"]
                < min(b["forecast_origin"], fold["start"]),
                "Late source",
            )
        validations.extend((k, i) for i in fold["validation"])
    with (DATA / "graph_choices.csv").open(encoding="utf8", newline="") as f:
        predictions = list(csv.DictReader(f))
    verify(
        len(predictions) == 385
        and len({(r[i]["dataset"], r[i]["forecast_origin"]) for _, i in validations}) == 215,
        "Query counts",
    )
    verify(
        [(k, r[i]["point"]) for k, i in validations]
        == [(int(v["fold"]), v["training_id"]) for v in predictions],
        "Query alignment",
    )
    losses = np.load(DATA / "training_policy_losses.npy", allow_pickle=False)
    verify(
        losses.shape == (750, len(POLICIES)) and np.isfinite(losses).all() and losses.min() >= 0,
        "Loss matrix",
    )
    indices = [i for _, i in validations]
    print("Graph pilot | 750 / 1440 nodes eligible | 385 cases | 215 origins")
    for mode in MODES:
        choices = [int(v[mode]) for v in predictions]
        verify(min(choices) >= 0 and max(choices) < len(POLICIES), "Policy index")
        error = 100 * losses[indices, choices].mean()
        verify(abs(error - result["models"][mode]["nmae_pct"]) < 1e-9, "Graph metric mismatch")
        print(f"{mode:20} {error:.6f}%")
    print("All published selection counts and errors above match.")


def main():
    for name, expected in document("checksums.json").items():
        verify(
            hashlib.sha256((DATA / name).read_bytes()).hexdigest() == expected,
            f"Checksum mismatch for {name}",
        )
    notes = records()
    verify([s["id"] for s in notes] == [f"m{i+1:04d}" for i in range(1440)], "Training index order")
    verify(sum(bool(s["available"]) for s in notes) == 754, "Availability mask")
    v = np.load(DATA / "memory_vectors.npy", allow_pickle=False)
    np.testing.assert_allclose(np.linalg.norm(v, axis=1), 1, atol=1e-5)
    # One vector from the undated subset probes lookup without self-retrieval.
    query = next(i for i, s in enumerate(notes) if not s["available"])
    hit = top1(v[query], "2025-01-01", notes, v)
    verify(
        hit["eligible"] == 754 and hit["source"]["id"] != notes[query]["id"],
        "Unexpected source pool",
    )
    print("Memory | 1,440 rows | 754 dated | 686 undated | 1,024 dimensions")
    verify_development()
    verify_graph()


if __name__ == "__main__":
    main()

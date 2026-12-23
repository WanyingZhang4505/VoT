"""Replay the policy selector from train-only features and separate historical method losses."""

import argparse
import csv
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn.functional import smooth_l1_loss
from features import (
    DATA,
    CONFIG,
    POLICIES,
    REL,
    MODES,
    SEEDS,
    verify,
    graph_for_fold,
    cohort,
    records,
    document,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from LLM.hic_graph_model import HICGraphSAGEForecaster

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
OPTIONS = ["fixed_source_new_time", "new_both"]


def standardize(a, n):
    mu = a[:n].mean(0)
    sd = a[:n].std(0)
    return np.clip((a - mu) / np.where(sd > 1e-7, sd, 1.0), -5, 5)


def mean_incoming(edges, kinds, values, n):
    out = np.zeros((n, len(REL), values.shape[1]))
    cnt = np.zeros((n, len(REL), 1))
    np.add.at(out, (edges[1], kinds), values)
    np.add.at(cnt, (edges[1], kinds), 1.0)
    return (out / np.maximum(cnt, 1.0)).reshape(n, -1)


def blocks(g, x, u):
    ix = np.asarray(g["edge_index"], int)
    rel = np.asarray(g["edge_type"], int)
    m = len(x)
    n = g["nfit"]
    verify(
        u.shape == (n, len(POLICIES)) and ix.min() >= 0 and ix[0].max() < n and ix[1].max() < m,
        "message range",
    )
    # Only released, strictly earlier source gains flow to a destination. Never append a node's own outcome.
    shares = mean_incoming(ix, rel, u[ix[0]], m)
    attrs = mean_incoming(ix, rel, np.asarray(g["edge_attr"]), m)
    neighbors = mean_incoming(ix, rel, x[ix[0]], m)
    return [standardize(a, n) for a in (x, attrs, shares, neighbors)]


def matrix(mode, parts, real, random):
    verify(mode in MODES, "unknown mode")
    graph = random if mode == "random_edge" else real
    use = [
        True,
        mode
        in (
            "concat",
            "sage_edge",
            "edge_stats",
            "random_edge",
            "utility",
            "concat_utility",
            "sage_utility",
        ),
        mode in ("utility", "concat_utility", "sage_utility"),
        mode in ("concat", "concat_utility"),
    ]
    x = np.concatenate(
        [p if on else np.zeros_like(p) for p, on in zip(parts, use, strict=True)], axis=1
    )
    # Negative control keeps real local and edge descriptors fixed, changing only message routing.
    active = {
        "time": [0],
        "semantic": [1],
        "both": [0, 1],
        "sage_edge": [0, 1],
        "sage_utility": [0, 1],
        "random_edge": [0, 1],
    }.get(mode, [])
    rel = np.asarray(graph["edge_type"])
    keep = np.isin(rel, active)
    return (
        torch.tensor(x, dtype=torch.float32),
        torch.tensor(np.asarray(graph["edge_index"])[:, keep], dtype=torch.long),
        torch.tensor(rel[keep], dtype=torch.long),
    )


def run_seed(batch, n, train_target, seed, retain=False):
    x, ix, rel = batch
    mask = ix[1] < n
    tix = ix[:, mask]
    trel = rel[mask]
    verify(tix.numel() == 0 or int(tix.max()) < n, "train edges")
    torch.manual_seed(seed)
    net = HICGraphSAGEForecaster(x.shape[1], CONFIG["hidden"], len(POLICIES) - 1, REL, dropout=0.0)
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"]
    )
    target = torch.tensor(10 * train_target[:, 1:], dtype=torch.float32)
    grad = None
    net.train()
    for step in range(CONFIG["epochs"]):
        optimizer.zero_grad(set_to_none=True)
        scores = net(x[:n], tix, trel, None)
        loss = smooth_l1_loss(scores, target, beta=1.0)
        loss.backward()
        if step == 0:
            grad = [
                [float(layer.weight.grad.norm()) for layer in group]
                for group in (net.input_neighbors, net.hidden_neighbors)
            ]
        optimizer.step()
    verify(torch.isfinite(loss).item(), "non-finite training")
    net.eval()
    with torch.no_grad():
        out = net(x, ix, rel, None)[n:].numpy() / 10
    verify(np.isfinite(out).all(), "prediction")
    saved = {name: v.detach().tolist() for name, v in net.state_dict().items()} if retain else None
    return (
        np.column_stack([np.zeros(len(out)), out]),
        dict(seed=seed, loss=float(loss.detach()), initial_neighbor_gradient=grad),
        saved,
    )


def variants(k, co, x, original):
    fold = co["folds"][k]
    rr = co["rows"]

    ids = {r["case_id"]: i for i, r in enumerate(rr)}
    with np.load(DATA / "graph.npz", allow_pickle=False) as data:
        idx = [r["id"] for r in records()]
        edges = data["edge_index"]
        types = data["edge_type"]
        attrs = data["edge_attr"]
    order = fold["fit"] + fold["purged"] + fold["validation"]
    loc = {g: j for j, g in enumerate(order)}
    n = original["nfit"]
    valid = set(fold["validation"])
    fixed = {}
    for a, b, t, v in zip(
        *original["edge_index"], original["edge_type"], original["edge_attr"], strict=True
    ):
        if b >= n and t == 1:
            fixed[original["ids"][b]] = (original["ids"][a], v)
    for opt in OPTIONS:
        links = []
        rel = []
        values = []
        for a, b, t, v in zip(*edges, types, attrs, strict=True):
            j = ids[idx[b]]
            if j not in loc:
                continue
            i = ids[idx[a]]
            if t == 1 and j in valid and opt == OPTIONS[0]:
                i, v = fixed[j]
            verify(
                i in loc
                and rr[i]["target_end"] < rr[i]["label_available_at"] < rr[j]["forecast_origin"],
                "edge time",
            )
            links.append([loc[i], loc[j]])
            rel.append(int(t))
            values.append(v)
        edge = np.array(links).T
        relation = np.asarray(rel)
        linkset = {(a, b, t) for (a, b), t in zip(links, rel, strict=True) if b < n}
        fixedset = {
            (a, b, t)
            for a, b, t in zip(*original["edge_index"], original["edge_type"], strict=True)
            if b < n
        }
        verify(linkset == fixedset, "fit adjacency changed")

        def agg(v):
            return standardize(mean_incoming(edge, relation, v, len(order)), n)

        parts = [
            standardize(x[order], n),
            agg(np.asarray(values)),
            np.zeros((len(order), 10)),
            agg(x[order][edge[0]]),
        ]
        g = dict(edge_index=edge.tolist(), edge_type=rel)
        yield opt, g, parts


def run(modes, refresh=False):
    co = cohort()
    x = co["x"]
    sim = co["vectors"] @ co["vectors"].T
    loss = np.load(DATA / "training_policy_losses.npy", allow_pickle=False)
    verify(
        loss.shape == (len(x), len(POLICIES)) and np.isfinite(loss).all(),
        "invalid training supervision",
    )
    choice = {}
    validation = []
    for k, fold in enumerate(co["folds"]):
        real = graph_for_fold(co, fold, x, sim)
        control = graph_for_fold(co, fold, x, sim, True) if "random_edge" in modes else real
        n = real["nfit"]
        bank = fold["fit"]
        validation.extend(fold["validation"])
        # Fit targets and historical messages come only from rows already settled at the fold boundary.
        u = loss[bank, :1] - loss[bank]
        parts = blocks(real, x[real["ids"]], u)
        count = len(fold["validation"])
        alternative = list(variants(k, co, x, real)) if refresh else []
        for mode in modes:
            batch = matrix(mode, parts, real, control)
            extra = {}
            if mode in ("concat", "sage_edge"):
                for opt, g, features in alternative:
                    newer = matrix(mode, features, g, g)
                    torch.testing.assert_close(newer[0][:n], batch[0][:n], rtol=1e-6, atol=1e-7)
                    extra[mode + "__" + opt] = newer
            predictions = {name: [] for name in [mode, *extra]}
            for seed in SEEDS:
                pred, _, weights = run_seed(batch, n, u, seed, retain=bool(extra))
                predictions[mode].append(pred)
                if not extra:
                    continue
                trained = HICGraphSAGEForecaster(
                    batch[0].shape[1], CONFIG["hidden"], len(POLICIES) - 1, REL, dropout=0.0
                )
                trained.load_state_dict({k: torch.tensor(v) for k, v in weights.items()})
                trained.eval()
                with torch.no_grad():
                    for name, (z, e, t) in extra.items():
                        scores = trained(z, e, t, None)[-count:].numpy() / 10
                        predictions[name].append(np.column_stack([np.zeros(count), scores]))
            for name, a in predictions.items():
                choice.setdefault(name, []).extend(np.mean(a, axis=0).argmax(axis=1).tolist())
        print(f"Fold {k+1} | {n} fit | {count} validation", flush=True)

    # Only after all choices are fixed, compare against the exported checkpoints.
    with (DATA / "graph_choices.csv").open(encoding="utf8", newline="") as f:
        gold = list(csv.DictReader(f))
    verify(
        [r["training_id"] for r in gold] == [co["rows"][i]["point"] for i in validation],
        "validation order",
    )
    summary = document("graph_results.json")
    for name, pick in choice.items():
        mae = 100 * float(loss[validation, pick].mean())
        key = "models" if name in MODES else "sensitivity"
        expected = summary[key][name]["nmae_pct"]
        match = (
            sum(int(r[name]) == p for p, r in zip(pick, gold, strict=True))
            if name in MODES
            else None
        )
        print(
            f"{name:36} {mae:.6f}%  reference {expected:.6f}%"
            + (f"  {match}/{len(gold)} choices match" if match is not None else "")
        )
        verify(
            abs(mae - expected) < 1e-6 and match in (None, len(gold)),
            f"{name} replay drift. Check PyTorch and NumPy versions.",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--all", action="store_true", help="Run all eleven registered learning modes."
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Also run the post-hoc neighborhood refresh comparison.",
    )
    opt = parser.parse_args()
    run(MODES if opt.all else ["local", "concat", "sage_edge", "random_edge"], opt.refresh)

"""Feature engineering, as-of eligibility and directed message routing for the training pilot."""

from pathlib import Path
from datetime import date
from collections import Counter
import calendar
import json
import math
import numpy as np

DATA = Path(__file__).resolve().parent / "data"


def document(name):
    return json.loads((DATA / name).read_bytes())


def verify(cond, msg):
    if not cond:
        raise ValueError(msg)


CONFIG = document("graph_protocol.json")
LOCAL, EDGE, REL = CONFIG["local"], CONFIG["edge"], CONFIG["relations"]
POLICIES, MODES, SEEDS = CONFIG["policy"], CONFIG["modes"], CONFIG["seeds"]


def records():
    return [json.loads(s) for s in (DATA / "notes.jsonl").read_bytes().splitlines()]


def cohort():
    """Recreate the expanding folds from pre-forecast metadata. No outcomes loaded."""
    bank = records()
    with np.load(DATA / "graph.npz", allow_pickle=False) as z:
        ids = z["graph_rows"]
        origins = z["origins"].tolist()
        x = z["x"][ids]
        v = z["semantic_vectors"]
    rows = []
    for i, o in zip(ids, origins, strict=True):
        item = bank[i]
        ds = item["dataset"]
        verify(
            ds in ("Environment", "Traffic") and o <= item["target_end"] < item["available"],
            "case chronology",
        )
        # The study covers one series per dataset. Never infer spatial links from that fact.
        rows.append(
            dict(
                point=item["id"],
                case_id=item["id"],
                dataset=ds,
                entity=ds,
                forecast_origin=o,
                horizon=item["horizon"],
                label_available_at=item["available"],
                target_end=item["target_end"],
            )
        )
    windows = CONFIG["windows"]
    folds = []
    for a, b in zip(windows, windows[1:]):
        fit = [i for i, r in enumerate(rows) if r["label_available_at"] < a]
        purge = [
            i for i, r in enumerate(rows) if r["forecast_origin"] < a <= r["label_available_at"]
        ]
        val = [i for i, r in enumerate(rows) if a <= r["forecast_origin"] < b]
        folds.append(dict(start=a, end=b, fit=fit, purged=purge, validation=val))
    return dict(rows=rows, x=x, vectors=v, folds=folds)


def month_days(first, offset):
    y, m = divmod(first.year * 12 + first.month - 1 + offset, 12)
    return calendar.monthrange(y, m + 1)[1]


def signals(r, hist):
    y = np.asarray(hist, dtype=np.float64)
    mo = r["frequency"] == "monthly"
    verify(y.shape == ((8,) if mo else (96,)) and np.isfinite(y).all(), "history shape")
    o = date.fromisoformat(r["forecast_origin"])
    last = date.fromisoformat(r["history_end"])
    gap = (o.year - last.year) * 12 + o.month - last.month - 1 if mo else (o - last).days - 1
    H = r["horizon"]
    scale = float(np.abs(y).mean())
    verify(scale > 0 and gap >= 0, "scale or gap")
    m = float(np.median(y))
    d = (y - m) / scale
    recent = float(np.median(y[-(3 if mo else 14) :]))
    z = np.linspace(-0.5, 0.5, len(y))
    corr = 0.0 if min(d[1:].std(), d[:-1].std()) < 1e-12 else np.corrcoef(d[1:], d[:-1])[0, 1]
    phase = o.month * math.pi / 6
    x = [
        int(mo),
        math.log1p(H),
        math.sin(phase),
        math.cos(phase),
        gap,
        math.log(scale),
        d.std(),
        np.median(abs(d)),
        d.mean(),
        d[-1],
        (recent - m) / scale,
        d[len(y) // 2 :].mean() - d[: len(y) // 2].mean(),
        z @ d / (z @ z),
        np.median(abs(np.diff(d))),
        corr,
        np.quantile(d, 0.1),
        np.quantile(d, 0.9),
        np.mean(np.diff(d >= 0) != 0),
    ]
    verify(len(x) == len(LOCAL) and np.isfinite(x).all(), "features")
    if mo:
        start = date.fromisoformat(r["history_start"])
        rate = np.median([v / month_days(start, j) for j, v in enumerate(y)])
        seasonal = [float(rate * month_days(o, j)) for j in range(H)]
    else:
        seasonal = [float(np.median(y[(len(y) + gap + j) % 7 :: 7])) for j in range(H)]
    forecasts = [[float(c)] * H for c in (m, y.mean(), recent, y[-1])] + [seasonal]
    return [float(v) for v in x], scale, forecasts


def banks(rows, fit, i):
    r = rows[i]
    o = r["forecast_origin"]
    return [
        j
        for j in fit
        if rows[j]["label_available_at"] < o
        and rows[j]["target_end"] < o
        and rows[j]["forecast_origin"] < o
    ]


def choose_sources(rows, fit, i, sim, scramble=False):
    r = rows[i]
    eligible = banks(rows, fit, i)
    same = [
        j
        for j in eligible
        if (rows[j]["dataset"], rows[j]["entity"]) == (r["dataset"], r["entity"])
    ]
    by_date = sorted({rows[j]["forecast_origin"] for j in same})
    ranked = sorted(eligible, key=lambda j: (-sim[i, j], rows[j]["point"]))
    if scramble:
        rng = np.random.default_rng(71000 + i)
        if by_date:
            by_date = [by_date[int(rng.integers(len(by_date)))]]
        if ranked:
            # Randomize the eligible semantic neighbor; preserve row count and time safety.
            ranked = [ranked[j] for j in rng.permutation(len(ranked))]
    prev = [j for j in same if rows[j]["forecast_origin"] == by_date[-1]] if by_date else []
    gap = float(sim[i, ranked[0]] - sim[i, ranked[1]]) if len(ranked) > 1 else 0.0
    # Similarity with runner-up is not meaningful under randomization.
    return prev, ranked[:1], 0.0 if scramble else gap, len(eligible)


def edge_info(src, dst, cos, gap, src_shift, dst_shift):
    t = date.fromisoformat(dst["forecast_origin"])
    age = (t - date.fromisoformat(src["forecast_origin"])).days
    lag = (t - date.fromisoformat(src["label_available_at"])).days
    verify(age > 0 and lag > 0 and src["target_end"] < dst["forecast_origin"], "future source")
    return [
        1.0,
        float(cos),
        float(gap),
        math.log1p(age),
        math.log(src["horizon"] / dst["horizon"]),
        float(src["dataset"] == dst["dataset"]),
        float(np.sign(src_shift) == np.sign(dst_shift)),
        math.log1p(lag),
    ]


def graph_for_fold(co, fold, x, sim, random=False):
    rows = co["rows"]
    fit = fold["fit"]
    ids = fit + fold["validation"]
    group = set(ids)
    verify(len(group) == len(ids), "duplicate nodes")
    seq = {idx: j for j, idx in enumerate(ids)}
    edges = []
    info = []
    kind = []
    n_sources = []
    summary = Counter()
    for i in ids:
        prev, top, gap, count = choose_sources(rows, fit, i, sim, random)
        n_sources.append(count)
        for et, sources in enumerate((prev, top)):
            for j in sources:
                a, b = rows[j], rows[i]
                edges.append([seq[j], seq[i]])
                kind.append(et)
                info.append(edge_info(a, b, sim[i, j], gap if et else 0.0, x[j][11], x[i][11]))
                summary[REL[et]] += 1
                if i in fold["validation"]:
                    summary["query_" + REL[et]] += 1
                    if et == 1:
                        summary["different_h"] += int(a["horizon"] != b["horizon"])
                        summary["different_domain"] += int(a["dataset"] != b["dataset"])
    return dict(
        ids=ids,
        edge_index=np.array(edges, dtype=int).T.tolist(),
        edge_type=kind,
        edge_attr=info,
        nfit=len(fit),
        n_sources=n_sources,
        summary=dict(summary),
        random=random,
    )

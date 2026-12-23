"""Optional, read-only context for a caller-specified primary memory. No outcome data."""

import json
import numpy as np
from features import LOCAL, EDGE, cohort, signals, edge_info, verify


def build_bank():
    co = cohort()
    return co["rows"], co["x"], co["vectors"]


def asof_features(query, history, query_vector, bank, *, fixed_point, bank_before=None):
    """For a new query pass a BGE-M3 vector of the pre-target numeric summary. A caller must specify the point."""
    verify(bool(fixed_point), "caller must pin Top-1")
    rows, x, vec = bank
    verify(
        query["history_end"] < query["forecast_origin"]
        and query["history_available_at"] <= query["forecast_origin"],
        "late history",
    )
    verify(
        query["dataset"] in ("Traffic", "Environment")
        and query["frequency"] == ("monthly" if query["dataset"] == "Traffic" else "daily"),
        "unsupported domain",
    )
    if query["dataset"] == "Traffic":
        verify(query["history_available_at"] < query["forecast_origin"], "late release")
    z, _, _ = signals(query, history)
    v = np.asarray(query_vector, dtype=float)
    verify(v.shape == (1024,) and np.isfinite(v).all() and np.linalg.norm(v) > 0, "query vector")
    sim = np.einsum("ij,j->i", vec, v / np.linalg.norm(v))
    cutoff = (
        query["forecast_origin"]
        if bank_before is None
        else min(bank_before, query["forecast_origin"])
    )
    permitted = [
        j
        for j, r in enumerate(rows)
        if r["label_available_at"] < cutoff
        and r["target_end"] < cutoff
        and r["forecast_origin"] < cutoff
        and r["case_id"] != query.get("case_id")
    ]
    order = sorted(permitted, key=lambda j: (-sim[j], rows[j]["point"]))
    matches = [j for j in order if rows[j]["point"] == fixed_point]
    result = dict(
        protocol="isolated GML1. Advisory only.",
        point=fixed_point,
        bank_before=cutoff,
        eligible=len(permitted),
        feature_order=LOCAL,
        query_x=z,
        edge_order=EDGE,
    )
    if not matches:
        # No substitution when the production source lacks a verified feature record.
        return dict(**result, status="unavailable", relations={})
    j = matches[0]
    others = [i for i in order if i != j]
    delta = float(sim[j] - sim[others[0]]) if others else 0.0
    same = [
        i
        for i in order
        if (rows[i]["dataset"], rows[i]["entity"]) == (query["dataset"], query["entity"])
    ]
    latest = max((rows[i]["forecast_origin"] for i in same), default=None)
    prev = sorted(i for i in same if rows[i]["forecast_origin"] == latest)
    relations = {}
    for rel, ix in (("time", prev), ("semantic", [j])):
        attrs = [
            edge_info(rows[i], query, sim[i], delta if rel == "semantic" else 0.0, x[i][11], z[11])
            for i in ix
        ]
        relations[rel] = dict(
            sources=[rows[i]["point"] for i in ix],
            source_origin=[rows[i]["forecast_origin"] for i in ix],
            n=len(ix),
            mean_x=x[ix].mean(axis=0).tolist() if ix else None,
            mean_edge_attr=np.mean(attrs, axis=0).tolist() if ix else None,
        )
    return dict(
        **result,
        status="ok",
        relations=relations,
        rank_in_rebuilt_bank=order.index(j) + 1,
        fixed_source_case=rows[j]["case_id"]
    )


def mechanism_cues(ctx):
    """Only observable comparisons. Do not disclose identifiers or any numerical series to the language model."""
    if ctx["status"] != "ok":
        return None
    fields = dict(zip(ctx["feature_order"], ctx["query_x"], strict=True))

    def sign(t):
        return "increasing" if t > 0 else "decreasing" if t < 0 else "unchanged"

    def flags(rel):
        r = ctx["relations"][rel]
        if not r["n"]:
            return None
        avg = dict(zip(ctx["feature_order"], r["mean_x"], strict=True))
        return dict(
            half_window_direction=sign(avg["half_shift"]),
            volatility_relative_to_query=(
                "higher"
                if avg["relative_sd"] > fields["relative_sd"]
                else "lower" if avg["relative_sd"] < fields["relative_sd"] else "equal"
            ),
        )

    return dict(
        query_half_window_direction=sign(fields["half_shift"]),
        publication_gap=bool(fields["gap_periods"]),
        previous_same_series=flags("time"),
        retrieved_source=flags("semantic"),
        interpretation="Compare the change between window halves and relative dispersion before transferring the method. A difference signals uncertainty and does not exclude the retrieved experience. No error direction is implied.",
    )


def attach_for_research(memory, ctx):
    """Opt-in experiment branch, never used by freeze.prompt on the primary replay."""
    from copy import deepcopy

    check = mechanism_cues(ctx)
    if check is None:
        return deepcopy(memory)
    verify(memory["case_id"] == ctx["fixed_source_case"], "wrong source")
    result = deepcopy(memory)
    correction = json.loads(result["correction"])
    verify("graph_context" not in correction, "duplicate graph context")
    correction["graph_context"] = check
    result["correction"] = json.dumps(
        correction, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return result

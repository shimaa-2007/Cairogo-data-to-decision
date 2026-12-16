"""Submitted Streamlit entry point for the CairoGo dashboard."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

"""CairoGo Streamlit dashboard starter. Run with streamlit run dashboard/app.py."""
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8-sig") as file:
        value = json.load(file)
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return value


def _summary_problems(
    decisions: pd.DataFrame,
    summary: dict[str, Any],
    rules: dict[str, Any],
) -> list[str]:
    costs = {
        action: float(details["cost"])
        for action, details in rules["actions"].items()
    }
    actions = decisions["action"]
    unknown_actions = sorted(set(actions) - set(costs))
    if unknown_actions:
        return [f"decisions.csv contains unknown action(s): {unknown_actions}"]

    action_counts = actions.value_counts().to_dict()
    n_requests = len(decisions)
    n_actions = int((actions != "NO_ACTION").sum())
    total_cost = sum(costs[action] for action in actions)
    total_benefit = float(decisions['est_benefit'].sum())
    capacity = math.floor(float(rules["capacity_share"]) * n_requests + 1e-9)
    budget = float(rules["budget_per_request"]) * n_requests
    expected_action_counts = {
        action: int(action_counts.get(action, 0)) for action in costs
    }
    try:
        reported_budget = float(summary["budget"])
        reported_cost = float(summary["total_cost"])
        reported_benefit = float(summary["est_benefit_total"])
    except (KeyError, TypeError, ValueError):
        return ["dashboard/summary.json is missing valid budget, cost, or benefit totals"]
    checks = [
        (summary.get("n_requests") == n_requests, "request count"),
        (summary.get("capacity") == capacity, "capacity"),
        (math.isclose(reported_budget, budget), "budget"),
        (summary.get("n_actions") == n_actions, "action count"),
        (summary.get("actions_by_type") == expected_action_counts, "actions by type"),
        (math.isclose(reported_cost, total_cost), "total cost"),
        (
            math.isclose(reported_benefit, total_benefit, abs_tol=0.01),
            "estimated benefit",
        ),
    ]
    return [f"dashboard/summary.json does not match decisions.csv: {label}" for ok, label in checks if not ok]


def main() -> None:
    st.set_page_config(page_title="CairoGo Operations", layout="wide")
    st.title("CairoGo Operations - risk and recommended actions")
    st.warning(
        "All money figures are simulated estimates under the published "
        "decision assumptions, not observed profit."
    )

    paths = {
        "results": ROOT / "results.json",
        "decisions": ROOT / "decisions.csv",
        "segments": ROOT / "segments.csv",
        "summary": ROOT / "dashboard" / "summary.json",
        "rules": ROOT / "DECISION_RULES.json",
    }
    missing = [str(path.relative_to(ROOT)) for path in paths.values() if not path.is_file()]
    if missing:
        st.error("Required dashboard input file(s) are missing: " + ", ".join(missing))
        st.stop()

    results = _read_json(paths["results"])
    summary = _read_json(paths["summary"])
    rules = _read_json(paths["rules"])
    decisions = pd.read_csv(paths["decisions"])
    segments = pd.read_csv(paths["segments"])

    required_decision_columns = {
        "trip_id", "action", "p_fail", "est_loss", "est_benefit",
    }
    missing_columns = required_decision_columns - set(decisions.columns)
    if missing_columns:
        st.error(f"decisions.csv is missing columns: {sorted(missing_columns)}")
        st.stop()
    if "cluster" not in segments.columns or "customer_id" not in segments.columns:
        st.error("segments.csv must contain customer_id and cluster columns.")
        st.stop()

    summary_problems = _summary_problems(decisions, summary, rules)
    if summary_problems:
        for problem in summary_problems:
            st.error(problem)
    else:
        st.success("Dashboard summary matches decisions.csv.")

    columns = st.columns(4)
    columns[0].metric("Public-holdout requests", f"{summary['n_requests']:,}")
    columns[1].metric(
        "Actions used / capacity",
        f"{summary['n_actions']:,} / {summary['capacity']:,}",
    )
    columns[2].metric(
        "Budget used (EGP)",
        f"{summary['total_cost']:,} / {summary['budget']:,}",
    )
    columns[3].metric(
        "Estimated benefit (EGP)",
        f"{summary['est_benefit_total']:,}",
    )

    st.header("1. Failure-risk summary and model comparison")
    validation = results.get("validation", {})
    model_names = {
        "logistic": "Logistic regression",
        "hgb": "HistGradientBoosting",
        "knn_fixed": "KNN (k=15)",
        "nn": "Neural network",
        "local_k": "Local-k",
    }
    model_rows = [
        {
            "Model": model_names.get(name, name),
            "AUC": metrics["auc"],
            "Recall @15%": metrics.get("recall_at_15"),
            "Brier score": metrics.get("brier"),
        }
        for name, metrics in validation.items()
        if isinstance(metrics, dict) and "auc" in metrics
    ]
    if model_rows:
        st.dataframe(pd.DataFrame(model_rows), hide_index=True, width="stretch")
    else:
        st.error("results.json does not contain validation model metrics.")

    st.header("2. Requests to act on first")
    priority = (
        decisions.loc[decisions["action"] != "NO_ACTION"]
        .sort_values(["est_benefit", "trip_id"], ascending=[False, True])
        .head(15)
    )
    st.dataframe(
        priority[["trip_id", "action", "p_fail", "est_loss", "est_benefit"]],
        hide_index=True,
        width="stretch",
    )

    st.header("3. Recommended actions and policy comparison")
    action_col, policy_col = st.columns(2)
    action_counts = pd.DataFrame(
        [
            {"Action": action, "Requests": count}
            for action, count in summary["actions_by_type"].items()
        ]
    )
    action_col.bar_chart(action_counts, x="Action", y="Requests")
    holdout = results.get("decision", {}).get("public_holdout", {})
    policy_benefits = holdout.get("est_benefit", {})
    if policy_benefits:
        benefit_rows = [
            {"Policy": name.replace("_", " ").title(), "Simulated benefit (EGP)": value}
            for name, value in policy_benefits.items()
        ]
        policy_col.dataframe(
            pd.DataFrame(benefit_rows),
            hide_index=True,
            width="stretch",
        )
    else:
        policy_col.error("results.json does not contain public-holdout policy benefits.")

    st.header("4. Customer segments")
    interpretations = results.get("segment_interpretations", {})
    customer_counts = (
        segments.groupby("cluster", as_index=False)
        .size()
        .rename(columns={"size": "Customers"})
    )
    customer_counts["Profile"] = customer_counts["cluster"].astype(str).map(interpretations)
    customer_counts["Profile"] = customer_counts["Profile"].fillna("No profile provided")
    st.dataframe(customer_counts, hide_index=True, width="stretch")

    segment_analysis = results.get("decision", {}).get("segments_analysis", {})
    segment_claim = segment_analysis.get("claim", "not reported")
    segment_difference = segment_analysis.get("difference")
    segment_std = segment_analysis.get("difference_std")
    if segment_difference is not None and segment_std is not None:
        st.caption(
            "Segment-policy validation: "
            f"{segment_claim.replace('_', ' ')}; simulated benefit difference "
            f"{segment_difference:,} EGP (bootstrap SD {segment_std:,} EGP)."
        )
    validation_segment_rows = segment_analysis.get("segment_table", [])
    if validation_segment_rows:
        st.subheader("Validation requests by segment")
        st.dataframe(
            pd.DataFrame(validation_segment_rows),
            hide_index=True,
            width="stretch",
        )

    st.header("5. Operational recommendation")
    proposed_benefit = policy_benefits.get("proposed")
    if proposed_benefit is not None:
        st.success(
            "Use the HistGradientBoosting risk ranking with the proposed "
            f"budget-priced policy. Its public-holdout simulated benefit is "
            f"{proposed_benefit:,} EGP. Treat customer segments as descriptive: "
            "validation found no measurable segment-policy improvement."
        )
    else:
        st.error("Cannot show the recommendation because proposed-policy results are missing.")


main()

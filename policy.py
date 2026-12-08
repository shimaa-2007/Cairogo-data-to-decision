"""CairoGo V4 decision policy  (contract: DECISION_NOTES.md)

    python policy.py --input requests.csv --predictions predictions.csv --output decisions.csv [--policy proposed] [--summary dashboard/summary.json]

  requests.csv     columns of holdout_inputs.csv (raw requests, any number of rows)
  predictions.csv  trip_id,p_fail  = the output of YOUR predict.py on the same requests
  decisions.csv    trip_id,action,p_fail,completed_trips,est_loss,est_benefit   (one row per request)

Reads only files next to this script: DECISION_RULES.json (copy it unchanged from the common zip) and
customer_history.csv (customer_id,completed_trips) that you build from trips.csv + recent_labelled.csv.
No network, no installs, no writes except --output / --summary. Must be deterministic.
"""
import argparse, json, math, os
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "DECISION_RULES.json"), encoding="utf-8-sig") as _f:
    RULES = json.load(_f)
ACTIONS = list(RULES["actions"])
REAL_ACTIONS = [a for a in ACTIONS if a != "NO_ACTION"]
COST = {a: float(RULES["actions"][a]["cost"]) for a in ACTIONS}
EFF = {a: float(RULES["actions"][a]["effectiveness"]) for a in ACTIONS}
POLICY_NAME = "budget_priced_lagrangian"


def capacity(n): return int(math.floor(RULES["capacity_share"] * n + 1e-9))      # complete - do not change
def budget(n): return RULES["budget_per_request"] * n                              # complete - do not change


def eligible(req, action):                                                         # complete - do not change
    if action == "REASSIGN_DRIVER":
        col = req["eta_estimate_min"] if "eta_estimate_min" in req.columns else pd.Series(np.nan, index=req.index)
        e = pd.to_numeric(col, errors="coerce")
        return (e.notna() & (e > 5)).to_numpy()
    return np.ones(len(req), dtype=bool)


def order(score, trip_id):                                                          # complete: published tie-break
    return np.lexsort((np.asarray(trip_id), -np.asarray(score)))


def est_loss(req, history):
    """Estimated failure loss in EGP for every request (see DECISION_RULES.json 'loss')."""
    rule = RULES["loss"]
    if len(req) == 0:
        return np.array([], dtype=int), np.array([], dtype=float)
    if "customer_id" not in req.columns:
        raw_trips = np.zeros(len(req), dtype=float)
    else:
        hist = history.copy()
        if pd.api.types.is_numeric_dtype(hist.index):
            cids = pd.to_numeric(req["customer_id"], errors="coerce")
        else:
            cids = req["customer_id"]
        raw_trips = cids.map(hist).fillna(0).to_numpy(dtype=float)
    raw_trips = np.maximum(np.nan_to_num(raw_trips, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    capped = np.minimum(raw_trips, float(rule["trip_cap"]))
    loss = float(rule["base_loss"]) + float(rule["per_completed_trip"]) * capped
    return raw_trips.astype(int), loss.astype(float)


def eib(p, loss, action):
    """Estimated incremental benefit of one action: p_fail * effectiveness * loss - cost (NO_ACTION = 0)."""
    p_arr = np.asarray(p, dtype=float)
    l_arr = np.asarray(loss, dtype=float)
    if action == "NO_ACTION":
        return np.zeros_like(p_arr, dtype=float)
    return p_arr * EFF[action] * l_arr - COST[action]


def no_action(req, p, loss): return np.array(["NO_ACTION"] * len(req), dtype=object)   # baseline 1 (complete)


def top_risk_contact(req, p, loss):
    """Baseline 2: the floor(15% N) highest p_fail requests get CONTACT_CUSTOMER, everything else NO_ACTION."""
    n = len(req)
    actions = np.array(["NO_ACTION"] * n, dtype=object)
    cap = capacity(n)
    if n == 0 or cap == 0:
        return actions
    idx = order(p, req["trip_id"])[:cap]
    actions[idx] = "CONTACT_CUSTOMER"
    return actions


def best_action(req, p, loss, lam=0.0):
    """For each request: the eligible action with the highest positive EIB - lam * cost (NO_ACTION if none)."""
    n = len(req)
    actions = np.array(["NO_ACTION"] * n, dtype=object)
    best_score = np.zeros(n, dtype=float)
    for act in REAL_ACTIONS:
        b = eib(p, loss, act)
        score = b - float(lam) * COST[act]
        ok = eligible(req, act) & (b > 0.0) & (score > best_score)
        actions[ok] = act
        best_score[ok] = score[ok]
    return actions, best_score


def cost_aware(req, p, loss):
    """Baseline 3: each request's best positive-EIB action; take requests by that EIB (published order) until capacity;
    skip a request whose action no longer fits the remaining budget (no downgrade)."""
    n = len(req)
    actions = np.array(["NO_ACTION"] * n, dtype=object)
    cap = capacity(n)
    rem_budget = float(budget(n))
    if n == 0 or cap == 0 or rem_budget <= 0.0:
        return actions
    cand_actions, cand_eib = best_action(req, p, loss, lam=0.0)
    used = 0
    for i in order(cand_eib, req["trip_id"]):
        if used >= cap:
            break
        act = cand_actions[i]
        if act == "NO_ACTION" or cand_eib[i] <= 0.0:
            break
        c = COST[act]
        if c <= rem_budget + 1e-9:
            actions[i] = act
            rem_budget -= c
            used += 1
    return actions


def proposed(req, p, loss):
    """Budget-priced Lagrangian policy with deterministic residual fill/upgrade.

    Solves the cardinality- and budget-constrained action-selection problem by finding the
    shadow price lam >= 0 per EGP of budget so that the top-capacity requests under
    (EIB - lam * cost) fit within the 3*N EGP budget, followed by a deterministic pass that
    fills or upgrades remaining capacity/budget with the highest positive-EIB gains.
    Every selected action is eligible and strictly positive-EIB.
    """
    n = len(req)
    cap = capacity(n)
    bud = float(budget(n))
    if n == 0 or cap == 0 or bud <= 0.0:
        return no_action(req, p, loss)

    p_arr = np.asarray(p, dtype=float)
    l_arr = np.asarray(loss, dtype=float)
    trip_ids = np.asarray(req["trip_id"])
    costs = np.array([COST[a] for a in ACTIONS], dtype=float)
    min_real_cost = float(min(COST[a] for a in REAL_ACTIONS))

    # Precompute EIB and eligibility matrix of shape (n, len(ACTIONS))
    eib_mat = np.zeros((n, len(ACTIONS)), dtype=float)
    elig_mat = np.ones((n, len(ACTIONS)), dtype=bool)
    for j, act in enumerate(ACTIONS):
        if act == "NO_ACTION":
            continue
        eib_mat[:, j] = eib(p_arr, l_arr, act)
        elig_mat[:, j] = eligible(req, act) & (eib_mat[:, j] > 0.0)

    real_indices = [j for j, a in enumerate(ACTIONS) if a != "NO_ACTION"]
    # Real actions ordered from cheapest to most expensive for downgrade/upgrade steps
    real_by_cost = sorted(real_indices, key=lambda j: costs[j])

    def _top_cap_selection(lam):
        obj = np.where(elig_mat, eib_mat - lam * costs[None, :], -np.inf)
        real_obj = obj[:, real_indices]
        best_pos = np.argmax(real_obj, axis=1)
        best_j = np.asarray(real_indices, dtype=int)[best_pos]
        best_obj = real_obj[np.arange(n), best_pos]
        valid = np.isfinite(best_obj) & (best_obj > 0.0)
        idx = order(np.where(valid, best_obj, -1e18), trip_ids)
        return best_j, valid, idx

    def _top_cap_cost(lam):
        best_j, valid, idx = _top_cap_selection(lam)
        top = [i for i in idx[:cap] if valid[i]]
        if not top:
            return 0.0
        return float(costs[best_j[top]].sum())

    def _evaluate_lam(lam):
        best_j, valid, idx = _top_cap_selection(lam)
        chosen = np.zeros(n, dtype=int)
        rem = bud
        used = 0
        for i in idx:
            if used >= cap or not valid[i]:
                break
            j = int(best_j[i])
            if costs[j] <= rem + 1e-9:
                chosen[i] = j
                rem -= costs[j]
                used += 1
            else:
                # Deterministic downgrade to best cheaper eligible positive-EIB action that fits
                cheaper = [j2 for j2 in reversed(real_by_cost) if costs[j2] < costs[j] and elig_mat[i, j2] and costs[j2] <= rem + 1e-9]
                if cheaper:
                    j2 = max(cheaper, key=lambda k: eib_mat[i, k])
                    chosen[i] = j2
                    rem -= costs[j2]
                    used += 1
        total_eib = float(eib_mat[np.arange(n), chosen].sum())
        return total_eib, chosen

    # 1. Binary search for budget-clearing shadow price lam* >= 0
    if _top_cap_cost(0.0) <= bud + 1e-9:
        lo, lam_star = 0.0, 0.0
    else:
        lo, hi = 0.0, 1.0
        while _top_cap_cost(hi) > bud + 1e-9 and hi < 1e6:
            hi *= 2.0
        for _ in range(36):
            mid = 0.5 * (lo + hi)
            if _top_cap_cost(mid) > bud + 1e-9:
                lo = mid
            else:
                hi = mid
        lam_star = hi

    # Evaluate lam=0, binary-search bracket, and fine local grid around lam*
    span = max(0.10, 0.25 * lam_star)
    grid = np.linspace(max(0.0, lam_star - span), lam_star + span, 21)
    candidates = sorted({0.0, lo, lam_star, *(float(x) for x in grid)})
    best_total, chosen = -1.0, np.zeros(n, dtype=int)
    for lam in candidates:
        tot, cj = _evaluate_lam(lam)
        if tot > best_total + 1e-12:
            best_total, chosen = tot, cj

    # 2. Deterministic residual fill & upgrade pass for leftover budget/capacity
    rem = bud - float(costs[chosen].sum())
    used = int((chosen > 0).sum())
    while rem >= min_real_cost - 1e-9:
        best_gain = 0.0
        best_move = None  # (row_idx, new_j, delta_cost, delta_used)

        if used < cap:
            unassigned = np.where(chosen == 0)[0]
            if len(unassigned) > 0:
                for j in real_by_cost:
                    if costs[j] <= rem + 1e-9:
                        ok = elig_mat[unassigned, j]
                        if ok.any():
                            rows = unassigned[ok]
                            vals = eib_mat[rows, j]
                            k = int(order(vals, trip_ids[rows])[0])
                            if vals[k] > best_gain + 1e-12:
                                best_gain = float(vals[k])
                                best_move = (int(rows[k]), j, float(costs[j]), 1)

        assigned = np.where(chosen > 0)[0]
        if len(assigned) > 0:
            for j in real_by_cost:
                mask = (costs[chosen[assigned]] < costs[j]) & elig_mat[assigned, j]
                if mask.any():
                    rows = assigned[mask]
                    dc = costs[j] - costs[chosen[rows]]
                    fits = dc <= rem + 1e-9
                    if fits.any():
                        rows = rows[fits]
                        dc = dc[fits]
                        gains = eib_mat[rows, j] - eib_mat[rows, chosen[rows]]
                        k = int(order(gains, trip_ids[rows])[0])
                        if gains[k] > best_gain + 1e-12:
                            best_gain = float(gains[k])
                            best_move = (int(rows[k]), j, float(dc[k]), 0)

        if best_move is None:
            break
        row_i, new_j, dc_m, du_m = best_move
        chosen[row_i] = new_j
        rem -= dc_m
        used += du_m

    return np.array([ACTIONS[j] for j in chosen], dtype=object)


POLICIES = {"no_action": no_action, "top_risk_contact": top_risk_contact, "cost_aware": cost_aware, "proposed": proposed}


def check(req, actions):                                                              # complete - do not change
    a = pd.Series(actions, dtype=object); bad = []
    if not a.isin(ACTIONS).all(): bad.append("unknown action")
    for x in ACTIONS:
        if ((a == x).to_numpy() & ~eligible(req, x)).any(): bad.append(f"{x} used on an ineligible request")
    if (a != "NO_ACTION").sum() > capacity(len(req)): bad.append("over capacity")
    if sum(COST.get(x, 0) for x in a) > budget(len(req)) + 1e-9: bad.append("over budget")
    if bad: raise SystemExit("policy violates constraints: " + "; ".join(bad))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--input", required=True); ap.add_argument("--predictions", required=True)
    ap.add_argument("--output", required=True); ap.add_argument("--policy", default="proposed", choices=list(POLICIES)); ap.add_argument("--summary")
    x = ap.parse_args()
    req = pd.read_csv(x.input).reset_index(drop=True); pr = pd.read_csv(x.predictions)
    if not pr["trip_id"].is_unique:
        raise SystemExit("predictions contain duplicate trip_id values")
    p = req[["trip_id"]].merge(pr[["trip_id", "p_fail"]], on="trip_id", how="left")["p_fail"].to_numpy(float)
    if len(p) > 0 and ((~np.isfinite(p)).any() or not ((p >= 0) & (p <= 1)).all()):
        raise SystemExit("predictions must give a finite p_fail in [0,1] for every request")
    hist = pd.read_csv(os.path.join(HERE, "customer_history.csv")).set_index("customer_id")["completed_trips"]
    trips, loss = est_loss(req, hist)
    actions = POLICIES[x.policy](req, p, loss); check(req, actions)
    ben = np.array([0.0 if a == "NO_ACTION" else float(eib([p[i]], [loss[i]], a)[0]) for i, a in enumerate(actions)], dtype=float)
    out = pd.DataFrame({
        "trip_id": req["trip_id"],
        "action": actions,
        "p_fail": p,
        "completed_trips": trips.astype(int),
        "est_loss": loss,
        "est_benefit": np.round(ben, 6),
    })
    out.to_csv(x.output, index=False)
    if x.summary:
        summary_dir = os.path.dirname(os.path.abspath(x.summary))
        if summary_dir:
            os.makedirs(summary_dir, exist_ok=True)
        s = {
            "n_requests": int(len(out)),
            "capacity": capacity(len(out)),
            "budget": budget(len(out)),
            "n_actions": int((out["action"] != "NO_ACTION").sum()),
            "actions_by_type": {a: int((out["action"] == a).sum()) for a in ACTIONS},
            "total_cost": float(sum(COST[a] for a in out["action"])),
            "est_benefit_total": round(float(out["est_benefit"].sum()), 2),
            "note": "estimated benefit under published assumptions - simulated, not observed profit",
        }
        with open(x.summary, "w", encoding="utf-8") as sf:
            json.dump(s, sf, indent=1)


if __name__ == "__main__":
    main()

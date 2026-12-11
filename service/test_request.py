"""Smoke and consistency test for the CairoGo service (standard library only).

    python service/test_request.py http://127.0.0.1:8000 [holdout_inputs.csv] [--n 40]

Without a CSV it only checks GET /health. With a CSV it takes the first N rows (default 40) and checks:
  1. POST /predict : one probability in [0, 1] per record, same trip_ids in the same order.
  2. POST /decide  : valid actions, capacity floor(15% N), budget 3 EGP per record, REASSIGN_DRIVER only if eta > 5.
  3. Consistency   : if predict.py and policy.py are next to the service folder, the API answers must be equal
                     to running those two scripts directly on the same rows.
  4. Edge cases    : unseen customer / driver / zone / weather value, missing values, a single record, bad requests.
The script exits with code 1 if any check fails.
"""
import csv
import json
import math
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DECISION_COLUMNS = ["trip_id", "action", "p_fail", "est_loss", "est_benefit"]
failures = []


def check(ok, label, detail=""):
    print(("PASS  " if ok else "FAIL  ") + label + (f"   ({detail})" if detail else ""))
    if not ok:
        failures.append(label)


# ---------- talking to the service ----------

def call(base, path, payload=None):
    """Return (status, parsed json). HTTP errors are returned, not raised."""
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            return response.status, json.loads(response.read().decode())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read().decode() or "{}")


# ---------- reading the requests ----------

def typed(text):
    """CSV text -> the JSON value a client would send (empty -> null, numbers -> numbers)."""
    if text == "":
        return None
    for convert in (int, float):
        try:
            return convert(text)
        except ValueError:
            pass
    return text


def read_records(csv_path, n):
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        rows = [row for _, row in zip(range(n), csv.DictReader(f))]
    return [{key: typed(value) for key, value in row.items()} for row in rows]


def write_csv(records, path):
    columns = list(records[0])
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        for record in records:
            writer.writerow(["" if record.get(c) is None else record[c] for c in columns])


# ---------- rules ----------

def load_rules():
    path = ROOT / "DECISION_RULES.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8-sig"))
    return {"actions": {"NO_ACTION": {"cost": 0}, "CONTACT_CUSTOMER": {"cost": 5}, "REASSIGN_DRIVER": {"cost": 15},
                        "OFFER_INCENTIVE": {"cost": 30}}, "capacity_share": 0.15, "budget_per_request": 3.0}


def check_decisions(records, answer, rules, name):
    """Constraints that can be checked from the API answer alone."""
    decisions = answer["decisions"]
    n = len(records)
    costs = {a: v["cost"] for a, v in rules["actions"].items()}
    capacity = math.floor(rules["capacity_share"] * n + 1e-9)
    acted = [d for d in decisions if d["action"] != "NO_ACTION"]
    eta = {r["trip_id"]: r.get("eta_estimate_min") for r in records}

    check([d["trip_id"] for d in decisions] == [r["trip_id"] for r in records], f"{name}: one decision per record, same order")
    check(all(list(d) == DECISION_COLUMNS for d in decisions), f"{name}: decision fields are {DECISION_COLUMNS}")
    check(all(d["action"] in costs for d in decisions), f"{name}: all actions are known")
    check(len(acted) <= capacity, f"{name}: capacity", f"{len(acted)} <= {capacity}")
    total_cost = sum(costs[d["action"]] for d in decisions)
    check(total_cost <= rules["budget_per_request"] * n + 1e-9, f"{name}: budget", f"{total_cost} <= {rules['budget_per_request'] * n}")
    bad_reassign = [d["trip_id"] for d in decisions
                    if d["action"] == "REASSIGN_DRIVER" and not (isinstance(eta[d["trip_id"]], (int, float)) and eta[d["trip_id"]] > 5)]
    check(not bad_reassign, f"{name}: REASSIGN_DRIVER only when eta > 5")
    check(answer["summary"]["n_requests"] == n and answer["summary"]["n_actions"] == len(acted),
          f"{name}: summary matches the decisions")


# ---------- running the team scripts directly ----------

def run_local(records, workdir):
    """predict.py then policy.py on the same rows. Returns (predictions, decisions) as lists of dict, or None."""
    predict, policy = ROOT / "predict.py", ROOT / "policy.py"
    if not (predict.exists() and policy.exists()):
        return None
    requests_csv, pred_csv, dec_csv = (Path(workdir) / x for x in ("req.csv", "pred.csv", "dec.csv"))
    write_csv(records, requests_csv)
    subprocess.run([sys.executable, str(predict), "--input", str(requests_csv), "--output", str(pred_csv)], cwd=ROOT, check=True)
    subprocess.run([sys.executable, str(policy), "--input", str(requests_csv), "--predictions", str(pred_csv),
                    "--output", str(dec_csv)], cwd=ROOT, check=True)
    with open(pred_csv, newline="") as f:
        predictions = list(csv.DictReader(f))
    with open(dec_csv, newline="") as f:
        decisions = list(csv.DictReader(f))
    return predictions, decisions


def compare_with_local(records, api_predictions, api_decisions, name):
    with tempfile.TemporaryDirectory() as workdir:
        local = run_local(records, workdir)
    if local is None:
        print(f"SKIP  {name}: predict.py / policy.py not found next to service/, consistency not checked")
        return
    local_predictions, local_decisions = local
    gap = max(abs(a["p_fail"] - float(b["p_fail"])) for a, b in zip(api_predictions, local_predictions))
    check(len(api_predictions) == len(local_predictions) and gap <= 1e-9, f"{name}: /predict equals predict.py", f"max diff {gap:.2e}")
    same_actions = [a["action"] for a in api_decisions] == [b["action"] for b in local_decisions]
    benefit_gap = max(abs(a["est_benefit"] - float(b["est_benefit"])) for a, b in zip(api_decisions, local_decisions))
    loss_gap = max(abs(a["est_loss"] - float(b["est_loss"])) for a, b in zip(api_decisions, local_decisions))
    check(same_actions, f"{name}: /decide actions equal policy.py")
    check(benefit_gap <= 1e-6 and loss_gap <= 1e-9, f"{name}: /decide est_loss and est_benefit equal policy.py",
          f"max diff {max(benefit_gap, loss_gap):.2e}")


# ---------- one full check of a batch ----------

def check_batch(base, records, rules, name):
    status, predicted = call(base, "/predict", {"records": records})
    check(status == 200, f"{name}: POST /predict answers 200", f"status {status}")
    status2, decided = call(base, "/decide", {"records": records})
    check(status2 == 200, f"{name}: POST /decide answers 200", f"status {status2}")
    if status != 200 or status2 != 200:
        print("      server said:", predicted if status != 200 else decided)
        return
    predictions = predicted["predictions"]
    check([p["trip_id"] for p in predictions] == [r["trip_id"] for r in records], f"{name}: /predict same trip_ids, same order")
    check(all(isinstance(p["p_fail"], float) and 0.0 <= p["p_fail"] <= 1.0 for p in predictions), f"{name}: every p_fail is in [0, 1]")
    check_decisions(records, decided, rules, name)
    check(all(abs(d["p_fail"] - p["p_fail"]) < 1e-12 for d, p in zip(decided["decisions"], predictions)),
          f"{name}: /decide p_fail equals /predict p_fail")
    compare_with_local(records, predictions, decided["decisions"], name)


# ---------- edge cases ----------

def unseen_values(records):
    """The same rows, but with values the model has never seen."""
    changed = [dict(r) for r in records]
    for i, record in enumerate(changed):
        if i % 4 == 0:
            record["customer_id"] = 900000000 + i
        if i % 4 == 1:
            record["driver_id"] = 800000000 + i
        if i % 5 == 0:
            record["pickup_zone"] = "Atlantis"
        if i % 6 == 0:
            record["weather"] = "snow"
        if i % 7 == 0:
            record["payment_method"] = "crypto"
    return changed


def missing_values(records):
    """The same rows, but with some fields missing (null)."""
    changed = [dict(r) for r in records]
    for i, record in enumerate(changed):
        for column in ("eta_estimate_min", "est_fare", "distance_km", "weather", "surge_multiplier")[: 1 + i % 5]:
            if column in record:
                record[column] = None
    return changed


def check_bad_requests(base, records):
    status, _ = call(base, "/predict", {"records": []})
    check(status == 400, "bad request: empty records -> 400", f"status {status}")
    status, _ = call(base, "/predict", {"rows": records})
    check(status == 422, "bad request: wrong key -> 422", f"status {status}")
    no_id = [{k: v for k, v in records[0].items() if k != "trip_id"}]
    status, _ = call(base, "/decide", {"records": no_id})
    check(status == 422, "bad request: record without trip_id -> 422", f"status {status}")
    status, _ = call(base, "/decide", {"records": [records[0], dict(records[0])]})
    check(status == 422, "bad request: duplicate trip_id in /decide -> 422", f"status {status}")


def main():
    args = [a for a in sys.argv[1:]]
    n = 40
    if "--n" in args:
        at = args.index("--n")
        n = int(args[at + 1])
        del args[at:at + 2]
    base = (args[0] if args else "http://127.0.0.1:8000").rstrip("/")

    status, body = call(base, "/health")
    check(status == 200 and body == {"status": "ok"}, "GET /health", str(body))
    if len(args) < 2:
        print("To test /predict and /decide, pass your pack's holdout_inputs.csv as the second argument.")
        raise SystemExit(1 if failures else 0)

    rules = load_rules()
    records = read_records(args[1], n)
    check_batch(base, records, rules, f"first {len(records)} rows")
    check_batch(base, unseen_values(records), rules, "unseen values")
    check_batch(base, missing_values(records), rules, "missing values")
    check_batch(base, records[:1], rules, "single record")
    check_bad_requests(base, records)

    print()
    print("ALL CHECKS PASSED" if not failures else f"{len(failures)} CHECK(S) FAILED: " + "; ".join(failures))
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()

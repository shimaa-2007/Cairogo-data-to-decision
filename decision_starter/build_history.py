"""Build customer_history.csv (customer_id,completed_trips) for policy.py.
python build_history.py <your_CairoGo_pack_folder>
completed_trips = number of requests of that customer with request_failed == 0 in trips.csv + recent_labelled.csv."""
from pathlib import Path
import sys
import pandas as pd

pack = Path(sys.argv[1])
trips = pd.read_csv(pack / "trips.csv", usecols=["customer_id", "request_failed"])
recent = pd.read_csv(pack / "recent_labelled.csv", usecols=["customer_id", "request_failed"])
labelled = pd.concat([trips, recent], ignore_index=True)
completed = labelled[labelled["request_failed"] == 0]
history = (
    completed.groupby("customer_id", as_index=False)
    .size()
    .rename(columns={"size": "completed_trips"})
    .sort_values("customer_id")
    .reset_index(drop=True)
)
history["completed_trips"] = history["completed_trips"].astype(int)

out_dir = Path(__file__).resolve().parent
if out_dir.name == "decision_starter":
    out_dir = out_dir.parent
out_path = out_dir / "customer_history.csv"
history.to_csv(out_path, index=False)
print(f"wrote {out_path} ({len(history)} customers)")

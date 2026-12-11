# CairoGo service (Part 3)

A small FastAPI service around the team's own scripts. It has no model logic of its own: it writes the
received records to a CSV file and runs `predict.py` (and `policy.py` for `/decide`) from the team ZIP root.
So the API answers are the same as the command-line answers.

## Files

| File | Job |
|---|---|
| `service/app.py` | the FastAPI app (`service.app:app`) |
| `service/requirements.txt` | pinned versions, taken unchanged from the starter |
| `service/test_request.py` | checks the endpoints and compares them with `predict.py` / `policy.py` |
| `service/Dockerfile` | from the starter (Member 5 tests the container) |

`app.py` finds the scripts with `ROOT = parent of service/`, so `predict.py`, `policy.py`, the model files,
`DECISION_RULES.json` and `customer_history.csv` must be at the ZIP root.

## Endpoints

| Method and path | Input | Output |
|---|---|---|
| `GET /health` | - | `{"status": "ok"}` |
| `POST /predict` | `{"records": [ {trip_id, ...columns of holdout_inputs.csv} ]}` | `{"predictions": [{"trip_id", "p_fail"}]}` |
| `POST /decide` | same body | `{"decisions": [{"trip_id", "action", "p_fail", "est_loss", "est_benefit"}], "summary": {...}}` |

For `/decide`, capacity (floor of 15% of the records) and budget (3 EGP per record) are computed for the batch that is sent.
The `summary` has the same fields as `dashboard/summary.json`.

Errors: empty `records` -> 400; a record without `trip_id`, or the same `trip_id` twice in one `/decide` batch -> 422;
a failing script -> 500 with the last lines of its error text.

## Run it

From the root of the team ZIP (the folder that contains `predict.py`):

    pip install -r service/requirements.txt
    uvicorn service.app:app --host 127.0.0.1 --port 8000

Test it (needs the pack's `holdout_inputs.csv`, which is not part of the ZIP):

    python service/test_request.py http://127.0.0.1:8000 <pack folder>/holdout_inputs.csv

The test takes the first 40 rows (`--n` changes this) and checks `/predict`, `/decide`, constraints, the
equality with `predict.py` / `policy.py`, requests with unseen values and missing values, a single record
and bad requests. It exits with code 1 if something fails.

## Docker

    docker build -f service/Dockerfile -t cairogo-team .
    docker run --rm -p 8000:8000 cairogo-team
    python service/test_request.py http://127.0.0.1:8000 <pack folder>/holdout_inputs.csv

The build context is the root of the team ZIP.

## What was tested (pack v03, Python 3.13, the pinned versions)

- Local test, first 40 holdout rows, plus a batch with unseen customer / driver / zone / weather / payment values,
  a batch with missing values, and a single record: all checks passed. Largest difference between the API and
  `predict.py` was about 1e-16; actions, `est_loss` and `est_benefit` from `/decide` were identical to `policy.py`.
- All 2879 holdout rows sent to `/predict` and `/decide`: `p_fail`, actions, `est_loss` and `est_benefit` were identical to the
  submitted `holdout_predictions.csv` and `decisions.csv` (0 differences). Time: about 3 seconds.
- A clean virtual environment with only `service/requirements.txt` installed ran the service and the test without errors.
- The test was also run against a copy of the service that was broken on purpose, and it reported the failures.
- The Docker image was **not** built in this environment (no Docker daemon). It has to be built and tested on a machine with Docker.

## Notes

- Every request starts `predict.py` (and `policy.py`) as a new process, so one call takes about one to two seconds.
  This is simple and keeps the service identical to the scripts; speed is not graded.
- The scripts read only files next to them and write only inside a temporary folder that is deleted after each request.

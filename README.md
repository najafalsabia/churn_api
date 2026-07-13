# Churn Prediction API

Serves the `churn-rf` pipeline trained in `churn_model.ipynb`, behind a FastAPI app.

## Project layout

```
churn_api/
├── app/
│   ├── main.py        # FastAPI app, routes, middleware, lifespan
│   ├── schemas.py      # Pydantic request/response models
│   ├── errors.py       # Exception classes + one error-envelope handler
│   └── predictor.py    # Loads model.joblib/metadata.json, validates, predicts
├── artifacts/
│   ├── model.joblib
│   └── metadata.json
└── requirements.txt
```

## Run it

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

Then open http://127.0.0.1:8000/docs for interactive Swagger docs.

## Try it

```bash
curl -X POST http://127.0.0.1:8000/v1/predictions \
  -H "Content-Type: application/json" \
  -d '{
        "tenure_months": 2,
        "monthly_charges": 95.5,
        "total_charges": 191.0,
        "support_tickets": 4,
        "contract_type": "month-to-month",
        "internet_service": "fiber",
        "has_streaming": false
      }'
```

Add `?explain=true` to get the top-3 feature importances alongside the prediction.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | liveness check, unversioned |
| GET | `/v1/model` | model name, version, metrics, feature schema |
| POST | `/v1/predictions` | score one customer → `201` + `Location` header |
| POST | `/v1/predictions:batch` | score up to 100 customers |
| GET | `/v1/predictions/{id}` | fetch a past prediction, `404` if unknown |
| GET | `/v1/predictions` | list past predictions, `?limit=&offset=&label=` |
| DELETE | `/v1/predictions/{id}` | remove a prediction, `204`, idempotent |

## 5 API design decisions I made and why

1. **`POST /v1/predictions` returns `201`, not `200`.**
   `200` means "here's the thing you asked for"; `201` means "I created a
   new resource, and here it is." A prediction here isn't just computed
   and forgotten - it's stored (in `predictions_store`) and can be
   fetched again later via `GET /v1/predictions/{id}`. That's a real
   resource creation, so it gets a `Location` header pointing at where
   to re-fetch it, exactly like creating a row in a database via a REST
   API.

2. **A prediction is a resource (`/v1/predictions`), not a verb
   (`/v1/predict`).** REST paths name *things*; HTTP methods supply the
   *verb*. `POST /v1/predictions` reads as "create a prediction" without
   needing "predict" anywhere in the URL - the same way `POST /articles`
   creates an article without a path called `/create-article`. This is
   also why the batch endpoint is `/v1/predictions:batch` rather than
   `/v1/predict-batch` - it's still the predictions collection, just a
   bulk-create variant of it.

3. **`422`, not `400`, for a bad `contract_type` or an out-of-range
   `monthly_charges`.** `400` means the request couldn't even be
   understood (e.g. broken JSON). Here the JSON parses fine - the
   *values* just violate the contract in `metadata.json` (wrong enum,
   number outside the trained range). That's a semantic problem with
   otherwise well-formed input, which is exactly what `422 Unprocessable
   Entity` is for. It also matches FastAPI's own convention for Pydantic
   validation failures, so clients get one consistent status code
   regardless of whether Pydantic or our own metadata check rejected the
   request.

4. **The model loads once, at startup (`lifespan`), not inside route
   handlers.** `joblib.load()` deserializes a whole sklearn Pipeline
   (scaler + one-hot encoder + a 300-tree forest) from disk - doing that
   on every request would add latency to every single call for no
   reason, since the artifact never changes while the process is
   running. Loading it once and stashing it on `app.state` also means a
   broken artifact fails loudly at startup instead of failing silently
   on request #1.

5. **`metadata.json` is validated against at runtime, not baked into
   Pydantic types.** Pydantic checks *shape* (is `tenure_months` an
   int?). `predictor.validate_customer()` checks the *contract* the
   model was actually trained on (is `92` a monthly_charges` the model
   has ever seen? is `"yearly"` even a valid `contract_type`?) by
   reading `metadata.json` at request time. Keeping this separate from
   the Pydantic schema means the notebook's data scientist can retrain
   with a different contract_type list next quarter and the API adapts
   without a code change to `schemas.py` or `main.py`.

## Other notes

- **Error envelope** - every error, whether raised by our own code
  (`APIError` subclasses), Pydantic/FastAPI validation, or an unhandled
  exception, comes back as `{"error": {"code", "message", "details"}}`
  via three exception handlers registered once in `main.py`. No route
  hand-builds an error dict.
- **`DELETE` is idempotent** - deleting an ID that's already gone still
  returns `204`, since the end state the client wanted (resource absent)
  is already true. It should never be a `404` just because someone else
  (or an earlier retry) deleted it first.
- **`X-Request-ID`** - a middleware assigns one if the caller didn't
  send one, and echoes it back on every response, request or error.
- **`503` + `Retry-After`** - if artifact loading fails at startup,
  `/health` reports `unavailable` and any prediction route raises
  `ModelUnavailableError`, which the handler turns into `503` with a
  `Retry-After: 5` header.
- **In-memory only** - `predictions_store` is a plain dict, per the
  spec. Restarting the process clears prediction history; `/v1/model`
  and the trained pipeline itself are unaffected since those come from
  the on-disk artifacts, not the store.

## Stretch goals implemented

- `?explain=true` on both prediction endpoints returns the top-3 global
  feature importances from the RandomForest (labelled honestly as
  global importances, not a true per-instance explanation like SHAP).
- `Retry-After: 5` header on every `503`.

## Stretch goals not implemented

- API-key auth (`401` when missing) - left out to keep the reference
  implementation focused on the REST design rules; the `APIError` /
  exception-handler pattern already in place would make adding a
  `require_api_key` dependency straightforward.

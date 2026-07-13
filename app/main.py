from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI, Query, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse

from app.errors import (
    APIError,
    NotFoundAPIError,
    PayloadTooLargeAPIError,
    api_error_handler,
    request_validation_handler,
    unhandled_exception_handler,
)
from app.predictor import ChurnPredictor
from app.schemas import (
    MAX_BATCH_SIZE,
    BatchPredictionRequest,
    CustomerInput,
    ErrorResponse,
    HealthResponse,
    ModelInfoResponse,
    PaginationMeta,
    PredictionListResponse,
    PredictionResponse,
)

# Store predictions in memory.
# Data is lost when the API restarts (no database is used).
predictions_store: dict[str, dict] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model once when the API starts.
    # Reusing it for every request is much faster than loading it each time.
    predictor = ChurnPredictor()
    predictor.load()
    app.state.predictor = predictor
    yield
    # No cleanup needed when the API shuts down.


app = FastAPI(
    title="Churn Prediction API",
    version="1.0.0",
    description="Serves the churn-rf model trained in churn_model.ipynb.",
    lifespan=lifespan,
)

app.add_exception_handler(APIError, api_error_handler)
app.add_exception_handler(RequestValidationError, request_validation_handler)
app.add_exception_handler(Exception, unhandled_exception_handler)


@app.middleware("http")
async def request_id_middleware(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    return response

# ---------------------------------------------------------------------------
# Simple website for non-technical users. This is NOT part of the REST API
# itself - it's a plain HTML page that calls the API endpoints above via
# JavaScript (fetch), so someone can use the model without knowing what
# JSON or Swagger even are.
# ---------------------------------------------------------------------------
FRONTEND_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Will this customer churn?</title>
<style>
  body { font-family: system-ui, sans-serif; max-width: 480px; margin: 40px auto; padding: 0 16px; color: #222; }
  h1 { font-size: 1.4rem; }
  label { display: block; margin-top: 14px; font-weight: 600; font-size: 0.9rem; }
  input, select { width: 100%; padding: 8px; margin-top: 4px; box-sizing: border-box; }
  button { margin-top: 20px; padding: 10px 16px; background: #2563eb; color: white; border: none; border-radius: 6px; font-size: 1rem; cursor: pointer; }
  button:disabled { background: #93b4f0; }
  #result { margin-top: 24px; padding: 16px; border-radius: 8px; display: none; }
  #result.churned { background: #fee2e2; border: 1px solid #ef4444; }
  #result.retained { background: #dcfce7; border: 1px solid #22c55e; }
  #result h2 { margin: 0 0 8px 0; font-size: 1.2rem; }
  #error { color: #b91c1c; margin-top: 12px; display: none; }
</style>
</head>
<body>
  <h1>Will this customer churn?</h1>
  <p>Fill in the customer's details and click Predict.</p>
 
  <form id="form">
    <label>Months as a customer (tenure)
      <input type="number" name="tenure_months" value="2" min="0" max="72" required>
    </label>
    <label>Monthly charges ($)
      <input type="number" step="0.01" name="monthly_charges" value="95.50" min="15" max="120" required>
    </label>
    <label>Total charges so far ($)
      <input type="number" step="0.01" name="total_charges" value="191.00" min="0" max="10000" required>
    </label>
    <label>Support tickets opened
      <input type="number" name="support_tickets" value="4" min="0" max="10" required>
    </label>
    <label>Contract type
      <select name="contract_type">
        <option value="month-to-month">Month-to-month</option>
        <option value="one-year">One year</option>
        <option value="two-year">Two years</option>
      </select>
    </label>
    <label>Internet service
      <select name="internet_service">
        <option value="fiber">Fiber</option>
        <option value="dsl">DSL</option>
        <option value="none">None</option>
      </select>
    </label>
    <label>Has streaming service?
      <select name="has_streaming">
        <option value="false">No</option>
        <option value="true">Yes</option>
      </select>
    </label>
    <button type="submit" id="submitBtn">Predict</button>
  </form>
 
  <div id="error"></div>
  <div id="result"></div>
 
<script>
document.getElementById("form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const btn = document.getElementById("submitBtn");
  const resultBox = document.getElementById("result");
  const errorBox = document.getElementById("error");
  resultBox.style.display = "none";
  errorBox.style.display = "none";
  btn.disabled = true;
  btn.textContent = "Predicting...";
 
  const form = e.target;
  const payload = {
    tenure_months: Number(form.tenure_months.value),
    monthly_charges: Number(form.monthly_charges.value),
    total_charges: Number(form.total_charges.value),
    support_tickets: Number(form.support_tickets.value),
    contract_type: form.contract_type.value,
    internet_service: form.internet_service.value,
    has_streaming: form.has_streaming.value === "true",
  };
 
  try {
    const res = await fetch("/v1/predictions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
 
    if (!res.ok) {
      errorBox.textContent = (data.error && data.error.message) || "Something went wrong.";
      errorBox.style.display = "block";
    } else {
      resultBox.className = data.label;
      resultBox.innerHTML =
        "<h2>" + (data.label === "churned" ? "Likely to churn" : "Likely to stay") + "</h2>" +
        "<p>Churn probability: <strong>" + (data.churn_probability * 100).toFixed(1) + "%</strong></p>" +
        "<p style='font-size:0.85rem;color:#555'>Model version " + data.model_version + "</p>";
      resultBox.style.display = "block";
    }
  } catch (err) {
    errorBox.textContent = "Could not reach the prediction service.";
    errorBox.style.display = "block";
  } finally {
    btn.disabled = false;
    btn.textContent = "Predict";
  }
});
</script>
</body>
</html>
"""
 
 
@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def frontend_home() -> str:
    return FRONTEND_HTML


# ---------------------------------------------------------------------------
# Health endpoint.
# It is not versioned because monitoring tools only need
# to check whether the API is running.
# ---------------------------------------------------------------------------
@app.get("/health", response_model=HealthResponse, tags=["health"])
def health_check(request: Request) -> HealthResponse:
    predictor: ChurnPredictor = request.app.state.predictor
    if predictor.is_loaded:
        return HealthResponse(status="ok", model_loaded=True, model_version=predictor.version)
    return HealthResponse(status="unavailable", model_loaded=False, model_version=None)


@app.get(
    "/v1/model",
    response_model=ModelInfoResponse,
    responses={503: {"model": ErrorResponse}},
    tags=["model"],
)
def get_model_info(request: Request) -> ModelInfoResponse:
    predictor: ChurnPredictor = request.app.state.predictor
    predictor._require_loaded()
    return ModelInfoResponse(**predictor.metadata)


# ---------------------------------------------------------------------------
# Predictions
# ---------------------------------------------------------------------------
def _build_prediction(predictor: ChurnPredictor, customer: CustomerInput, explain: bool) -> PredictionResponse:
    data = customer.model_dump()
    predictor.validate_customer(data)  # Validate the input before prediction.
    prob = predictor.predict(data)
    label = predictor.label_for(prob)

    record = PredictionResponse(
        id=f"pred_{uuid.uuid4().hex[:12]}",
        churn_probability=round(prob, 4),
        label=label,
        threshold=predictor.metadata["threshold"],
        model_version=predictor.version,
        created_at=datetime.now(timezone.utc),
        explanation=predictor.explain(data) if explain else None,
    )
    predictions_store[record.id] = record.model_dump(mode="json")
    return record


@app.post(
    "/v1/predictions",
    response_model=PredictionResponse,
    status_code=status.HTTP_201_CREATED,
    responses={422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    tags=["predictions"],
)
def create_prediction(
    customer: CustomerInput,
    response: Response,
    request: Request,
    explain: bool = Query(
        False,
        description=(
            "If true, also return the top 3 factors that most influence "
            "this prediction (e.g. contract length, monthly charges)."
        ),
    ),
) -> PredictionResponse:
    predictor: ChurnPredictor = request.app.state.predictor
    record = _build_prediction(predictor, customer, explain)
    # 201 means "I created a new resource" - a prediction we now store and
    # can fetch again later is exactly that, unlike a GET which just reads.
    # Location tells the client where to re-fetch this exact resource.
    response.headers["Location"] = f"/v1/predictions/{record.id}"
    return record


@app.post(
    "/v1/predictions:batch",
    response_model=list[PredictionResponse],
    responses={413: {"model": ErrorResponse}, 422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    tags=["predictions"],
)
def create_predictions_batch(
    batch: BatchPredictionRequest,
    request: Request,
    explain: bool = Query(
        False,
        description=(
            "If true, also return the top 3 factors that most influence "
            "each prediction (e.g. contract length, monthly charges)."
        ),
    ),
) -> list[PredictionResponse]:
    if len(batch.items) > MAX_BATCH_SIZE:
        # 413: the request itself is "too big" for this endpoint's
        # contract, independent of whether any single item is valid.
        raise PayloadTooLargeAPIError(limit=MAX_BATCH_SIZE, received=len(batch.items))

    predictor: ChurnPredictor = request.app.state.predictor
    return [_build_prediction(predictor, item, explain) for item in batch.items]


@app.get(
    "/v1/predictions/{prediction_id}",
    response_model=PredictionResponse,
    responses={404: {"model": ErrorResponse}},
    tags=["predictions"],
)
def get_prediction(prediction_id: str) -> PredictionResponse:
    record = predictions_store.get(prediction_id)
    if record is None:
        raise NotFoundAPIError(resource="prediction", resource_id=prediction_id)
    return PredictionResponse(**record)


@app.get(
    "/v1/predictions",
    response_model=PredictionListResponse,
    tags=["predictions"],
)
def list_predictions(
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    label: Literal["retained", "churned"] | None = Query(
        None, description="Show only predictions with this outcome"
    ),
) -> PredictionListResponse:
    items = list(predictions_store.values())
    if label is not None:
        items = [p for p in items if p["label"] == label]
    items.sort(key=lambda p: p["created_at"], reverse=True)

    total = len(items)
    page = items[offset : offset + limit]
    return PredictionListResponse(
        data=[PredictionResponse(**p) for p in page],
        pagination=PaginationMeta(limit=limit, offset=offset, total=total),
    )


@app.delete(
    "/v1/predictions/{prediction_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    tags=["predictions"],
)
def delete_prediction(prediction_id: str) -> Response:
    # Idempotent on purpose: deleting something that's already gone still
    # ends with "the resource does not exist", which is what the client
    # wanted - so it's a 204, not a 404. A second identical DELETE call
    # should never fail just because the first one already succeeded.
    predictions_store.pop(prediction_id, None)
    return Response(status_code=status.HTTP_204_NO_CONTENT)

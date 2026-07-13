"""
Manages the trained model and metadata.

Routes never access the model files directly.
They only use the ChurnPredictor methods, making the code easier
to maintain if the model changes in the future.
"""
from __future__ import annotations

import json
import pathlib
from typing import Any

import joblib
import pandas as pd

from app.errors import ModelUnavailableError, ValidationAPIError

ARTIFACTS_DIR = pathlib.Path(__file__).resolve().parent.parent / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"


class ChurnPredictor:
    """Load the model once when the API starts and reuse it for all requests."""

    def __init__(self) -> None:
        self.pipeline = None
        self.metadata: dict[str, Any] | None = None
        self.is_loaded = False
        self.load_error: str | None = None

    def load(self) -> None:
        try:
            self.pipeline = joblib.load(MODEL_PATH)
            self.metadata = json.loads(METADATA_PATH.read_text())
            self.is_loaded = True
        except Exception as exc:  # Catch any error while loading the model or metadata.
            self.is_loaded = False
            self.load_error = str(exc)

    def _require_loaded(self) -> None:
        if not self.is_loaded or self.pipeline is None or self.metadata is None:
            raise ModelUnavailableError(
                reason=self.load_error or "model artifacts not loaded"
            )

    # -------------------------------------------------------------
    # Validate customer data using metadata.json.
    #
    # Pydantic checks data types (int, float, string, ...).
    # metadata.json checks business rules such as:
    # - Allowed value ranges
    # - Valid enum values
    #
    # Keeping these rules here makes them easy to update without
    # changing the API routes or Pydantic models.
    # -------------------------------------------------------------
    def validate_customer(self, customer: dict[str, Any]) -> None:
        self._require_loaded()
        feature_specs: dict[str, Any] = self.metadata["features"]
        errors: list[dict[str, str]] = []

        for name, spec in feature_specs.items():
            if name not in customer:
                errors.append({"field": name, "message": "field is required"})
                continue

            value = customer[name]
            ftype = spec["type"]

            if ftype in ("int", "float"):
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    errors.append({"field": name, "message": f"expected a number, got {type(value).__name__}"})
                    continue
                if value < spec["min"] or value > spec["max"]:
                    errors.append(
                        {
                            "field": name,
                            "message": f"must be between {spec['min']} and {spec['max']}, got {value}",
                        }
                    )
            elif ftype == "enum":
                if value not in spec["values"]:
                    errors.append(
                        {
                            "field": name,
                            "message": f"must be one of {spec['values']}, got {value!r}",
                        }
                    )
            elif ftype == "bool":
                if not isinstance(value, bool):
                    errors.append({"field": name, "message": f"expected a boolean, got {type(value).__name__}"})

        if errors:
            raise ValidationAPIError(details=errors)

    # ------------------------------------------------------------------
    def predict(self, customer: dict[str, Any]) -> float:
        self._require_loaded()
        row = pd.DataFrame([customer])
        prob = float(self.pipeline.predict_proba(row)[0, 1])
        return prob

    def label_for(self, probability: float) -> str:
        threshold = self.metadata["threshold"]
        classes = self.metadata["classes"]  # ["retained", "churned"]
        return classes[1] if probability >= threshold else classes[0]

    # ------------------------------------------------------------------
    def explain(self, customer: dict[str, Any], top_n: int = 3) -> list[dict[str, float]]:
        """
        Return the most important features used by the model.

        Note:
        Random Forest feature importances are global for the model,
        not specific to the current customer.
        For per-customer explanations, tools such as SHAP are required.
        """
        self._require_loaded()
        preprocess = self.pipeline.named_steps["preprocess"]
        clf = self.pipeline.named_steps["clf"]

        feature_names = preprocess.get_feature_names_out()
        importances = clf.feature_importances_

        ranked = sorted(zip(feature_names, importances), key=lambda t: t[1], reverse=True)
        return [{"feature": name, "importance": round(float(imp), 4)} for name, imp in ranked[:top_n]]

    @property
    def version(self) -> str:
        self._require_loaded()
        return self.metadata["version"]

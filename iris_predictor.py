import joblib
import pandas as pd
from pathlib import Path


class IrisPredictor:
    def __init__(self, model_path: str = None):
        base_dir = Path(__file__).resolve().parent
        self.model_path = Path(model_path) if model_path else base_dir / "iris_model.pkl"
        self.model = self._load_model()

    def _load_model(self, model_path: str = None):
        path = Path(model_path) if model_path else self.model_path
        return joblib.load(path)

    def predict(self, features: dict) -> dict:
        expected_columns = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
        missing = [col for col in expected_columns if col not in features]
        if missing:
            raise ValueError(f"Missing feature keys: {missing}")

        data = pd.DataFrame([{col: features[col] for col in expected_columns}])
        prediction = self.model.predict(data)[0]
        result = {"prediction": str(prediction)}

        if hasattr(self.model, "predict_proba"):
            probabilities = self.model.predict_proba(data)[0]
            result["probabilities"] = {
                str(label): float(value)
                for label, value in zip(self.model.classes_, probabilities)
            }

        return result
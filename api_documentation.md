# Iris Prediction API Documentation

## Overview
This app exposes a FastAPI endpoint for Iris species prediction using a saved model.

- API file: `prediction/api.py`
- Model loader: `prediction/iris_predictor.py`
- Model file: `prediction/iris_model.pkl`
- Requirements: `prediction/requirements.txt`

## Installation

Install the prediction app dependencies:

```bash
cd prediction
pip install -r requirements.txt
```

## Run the API

Start the API server:

```bash
cd prediction
uvicorn api:app --reload
```

Default URL:
- `http://127.0.0.1:8000`

## Endpoints

### Health check

- `GET /health`

Response:

```json
{
  "status": "ok"
}
```

### Predict Iris species

- `POST /predict`
- Content-Type: `application/json`

Request body:

```json
{
  "sepal_length": 5.1,
  "sepal_width": 3.5,
  "petal_length": 1.4,
  "petal_width": 0.2
}
```

Response:

```json
{
  "prediction": "setosa",
  "probabilities": {
    "setosa": 0.98,
    "versicolor": 0.01,
    "virginica": 0.01
  }
}
```

## Request schema

`IrisFeatures`

- `sepal_length` (float)
- `sepal_width` (float)
- `petal_length` (float)
- `petal_width` (float)

## Response schema

`PredictionResponse`

- `prediction` (string)
- `probabilities` (object | null)

## Notes

- The app loads the pre-trained model from `prediction/iris_model.pkl`.
- Input must include all four feature keys.
- If any key is missing, the API returns a `400` error.
- If prediction fails internally, the API returns a `500` error.

## Example cURL

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "sepal_length": 5.1,
    "sepal_width": 3.5,
    "petal_length": 1.4,
    "petal_width": 0.2
  }'
```

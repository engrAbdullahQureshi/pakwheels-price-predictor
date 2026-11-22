# PakWheels Car Price Predictor (API + UI)

The serving layer for a car price classifier trained on 62,302 PakWheels used-car listings: a **FastAPI** prediction service and a **Streamlit** front end. Given a car's specifications, it predicts whether the car is **High Price** or **Low Price** (above or below the median listing price). The underlying SVM reaches 92.4% test accuracy.

The full pipeline (data-quality validation, cleaning, training and the trained model file) lives in **[ML-Deployment-Pipeline-PakWheels](https://github.com/engrAbdullahQureshi/ML-Deployment-Pipeline-PakWheels)**.

## How it works

- **`backend.py`** loads the trained model bundle (SVM + scaler + label encoders) once at startup and exposes `POST /predict`. Inputs are validated with Pydantic, then encoded and scaled exactly as during training.
- **`frontend.py`** is a Streamlit form that sends the car's details to the API and shows the predicted category.

## Run

```bash
pip install fastapi uvicorn pydantic joblib numpy scikit-learn streamlit requests

# copy models/pakwheels_svm_model.pkl from the pipeline repo into ./models/
uvicorn backend:app --reload      # API on http://localhost:8000
streamlit run frontend.py         # UI
```

Example request:

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"year": 2018, "engine": 1300, "mileage": 45000, "transmission": "Manual", "fuel": "Petrol", "body": "Sedan", "city": "Lahore"}'
```

## Tech

FastAPI, Pydantic, Uvicorn, scikit-learn, joblib, Streamlit

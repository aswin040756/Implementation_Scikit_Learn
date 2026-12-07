# Simple ML Pipeline, K-Means & FastAPI Serving

A minimal beginner-friendly project covering:
1. K-Means clustering + Elbow method (`kmeans_elbow.py`)
2. `StandardScaler` + `Pipeline` + `joblib` saving & versioning (`train.py`)
3. FastAPI startup loading, Pydantic validation, and `POST /predict` (`app.py`)

## 1. Run K-Means & Elbow Method
```bash
python kmeans_elbow.py
```
This prints inertia for `k=1..6` and saves `elbow_plot.png`.

## 2. Train & Save the Pipeline
```bash
python train.py
```
This trains a `StandardScaler` + `LogisticRegression` pipeline on the Iris dataset and saves `model.joblib` (with `version: "1.0.0"`).

## 3. Start the FastAPI Server
```bash
uvicorn app:app --reload
```

## 4. Test in Swagger UI
Open your browser at:
http://127.0.0.1:8000/docs

Click **POST /predict** -> **Try it out** -> **Execute** with sample JSON:
```json
{
  "sepal_length": 5.1,
  "sepal_width": 3.5,
  "petal_length": 1.4,
  "petal_width": 0.2
}
```

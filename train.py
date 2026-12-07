import joblib
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# 1. Load a simple built-in dataset
iris = load_iris()
X, y = iris.data, iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 2. Wrap preprocessing (StandardScaler) + model in a Pipeline
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=200)),
])

# 3. Train the pipeline
pipeline.fit(X_train, y_train)
accuracy = pipeline.score(X_test, y_test)
print(f"Test Accuracy: {accuracy:.2f}")

# 4. Save pipeline + basic version metadata with joblib
model_bundle = {
    "pipeline": pipeline,
    "version": "1.0.0",
    "classes": iris.target_names.tolist(),
}
joblib.dump(model_bundle, "model.joblib")
print("Saved model.joblib (version 1.0.0)")

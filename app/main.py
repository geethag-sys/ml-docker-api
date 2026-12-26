import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field

artifact = joblib.load("model.joblib")
model = artifact["model"]
target_names = artifact["target_names"]

app = FastAPI(title="Iris Classifier API")


class IrisFeatures(BaseModel):
    sepal_length: float = Field(..., example=5.1)
    sepal_width: float = Field(..., example=3.5)
    petal_length: float = Field(..., example=1.4)
    petal_width: float = Field(..., example=0.2)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
def predict(features: IrisFeatures) -> dict[str, str | int]:
    row = [[
        features.sepal_length,
        features.sepal_width,
        features.petal_length,
        features.petal_width,
    ]]
    class_id = int(model.predict(row)[0])
    return {
        "class_id": class_id,
        "species": target_names[class_id],
    }

import pandas as pd
import numpy as np
import gradio as gr
import joblib

from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# -------------------------------
# Load and prepare dataset
# -------------------------------
df = pd.read_csv("insurance.csv")

# Feature engineering
df["age_bmi_interaction"] = df["age"] * df["bmi"]

X = df.drop("charges", axis=1)
y = df["charges"]

numeric_features = ["age", "bmi", "children", "age_bmi_interaction"]
categorical_features = ["sex", "smoker", "region"]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(drop="first"), categorical_features)
    ]
)

model = RandomForestRegressor(
    n_estimators=200,
    max_depth=20,
    random_state=42
)

pipeline = Pipeline(
    steps=[
        ("preprocessing", preprocessor),
        ("model", model)
    ]
)

pipeline.fit(X, y)

# -------------------------------
# Prediction function
# -------------------------------
def predict_charges(age, bmi, children, sex, smoker, region):
    input_df = pd.DataFrame([{
        "age": age,
        "bmi": bmi,
        "children": children,
        "sex": sex,
        "smoker": smoker,
        "region": region,
        "age_bmi_interaction": age * bmi
    }])

    prediction = pipeline.predict(input_df)[0]
    return f"Estimated Insurance Charge: ${prediction:.2f}"

# -------------------------------
# Gradio Interface
# -------------------------------
interface = gr.Interface(
    fn=predict_charges,
    inputs=[
        gr.Number(label="Age"),
        gr.Number(label="BMI"),
        gr.Number(label="Children"),
        gr.Dropdown(["male", "female"], label="Sex"),
        gr.Dropdown(["yes", "no"], label="Smoker"),
        gr.Dropdown(
            ["southwest", "southeast", "northwest", "northeast"],
            label="Region"
        ),
    ],
    outputs="text",
    title="Insurance Cost Prediction App",
    description="Predict insurance charges using Machine Learning"
)

interface.launch()

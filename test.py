import numpy as np
import joblib
from itertools import product

# Load model
model = joblib.load("model/logistic_Regression_model.pkl")

# Define wider ranges for features
ranges = {
    "Pregnancies": [0.0, 1.0, 2.0],
    "Glucose": [60.0, 70.0, 80.0, 90.0, 100.0],
    "BloodPressure": [50.0, 60.0, 70.0, 80.0],
    "SkinThickness": [10.0, 20.0, 25.0, 30.0],
    "Insulin": [10.0, 20.0, 50.0, 100.0],
    "BMI": [15.0, 18.0, 22.0, 26.0],
    "DPF": [0.05, 0.1, 0.2, 0.3],
    "Age": [20.0, 25.0, 30.0, 35.0]
}

keys = list(ranges.keys())
combinations = product(*(ranges[k] for k in keys))

negative_case = None
positive_case = None

for comb in combinations:
    arr = np.array([comb])
    pred = model.predict(arr)[0]
    if pred == 0 and negative_case is None:
        negative_case = arr
    if pred == 1 and positive_case is None:
        positive_case = arr
    if negative_case is not None and positive_case is not None:
        break

if negative_case is not None:
    print("Negative case input:", negative_case[0], "Prediction: 0")
else:
    print("No negative case found in this range!")

if positive_case is not None:
    print("Positive case input:", positive_case[0], "Prediction: 1")
else:
    print("No positive case found in this range!")

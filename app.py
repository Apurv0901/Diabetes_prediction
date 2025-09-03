from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

# Load trained model and scaler
model = joblib.load("model/log_reg_model.pkl")
scaler = joblib.load("model/scaler.pkl")   # <-- save your scaler during training

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/form")
def form_page():
    return render_template("form.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get form values
        gender = request.form["Gender"]
        pregnancies = float(request.form.get("Pregnancies", 0))

        if gender == "Male":
            pregnancies = 0.0  # force Pregnancies = 0 for males

        glucose = float(request.form["Glucose"])
        blood_pressure = float(request.form["BloodPressure"])
        skin_thickness = float(request.form["SkinThickness"])
        insulin = float(request.form["Insulin"])
        bmi = float(request.form["BMI"])
        dpf = float(request.form["DiabetesPedigreeFunction"])
        age = float(request.form["Age"])

        # Arrange into numpy array (1 row, 8 features)
        features = np.array([[pregnancies, glucose, blood_pressure,
                              skin_thickness, insulin, bmi, dpf, age]])

        # Scale features before prediction
        features_scaled = scaler.transform(features)

        # Predict
        prediction = model.predict(features_scaled)[0]

        outcome = "Positive (Diabetes Detected)" if prediction == 1 else "Negative (No Diabetes)"

        return render_template("form.html", result=outcome)

    except Exception as e:
        return render_template("form.html", result=f"Error: {str(e)}")

if __name__ == "__main__":
    app.run(debug=True)

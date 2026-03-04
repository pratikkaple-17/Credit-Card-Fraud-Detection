
import joblib
import numpy as np

# Load model and scaler
model = joblib.load("../models/knn_model.pkl")
scaler = joblib.load("../models/scaler.pkl")

#  input
sample = [0.1] * 30

sample = np.array(sample).reshape(1, -1)
sample = scaler.transform(sample)

prediction = model.predict(sample)
probability = model.predict_proba(sample)

print("Prediction:", prediction[0])
print("Fraud Probability:", probability[0][1])
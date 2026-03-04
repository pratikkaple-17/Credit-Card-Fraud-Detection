import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix 
import joblib
import os

# Load the dataset
df = pd.read_csv("../data/creditcard.csv")

# Separate features and target variable
X = df.drop('Class', axis=1)
y = df['Class']

# Split the dataset into training and testing sets
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Standardize the features
scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)   

# Train the KNN model
knn = KNeighborsClassifier(n_neighbors=5,weights="distance")
knn.fit(x_train_scaled, y_train)

# Predict the test set results
y_pred = knn.predict(x_test)    
# Evaluate the model
print(confusion_matrix(y_test, y_pred))     
print(classification_report(y_test, y_pred))

# Save the trained model and scaler
os.makedirs("models", exist_ok=True)
joblib.dump(knn, 'models/knn_model.pkl')
joblib.dump(scaler, 'models/scaler.pkl')

print("Model and scaler saved successfully.")


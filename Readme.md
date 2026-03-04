#  Credit Card Fraud Detection using KNN Model

## Project Overview
This project aims to detect fraudulent credit card transactions using Machine Learning.  
The dataset contains anonymized transaction features and a highly imbalanced target variable.

The final model selected for this project is **K-Nearest Neighbors (KNN)**.

---

##  Problem Statement
Credit card fraud is a major issue in the financial industry.  
The objective of this project is to build a classification model that can accurately identify fraud transactions while minimizing false positives.

---

##  Dataset Information
- Source: Kaggle Credit Card Fraud Detection Dataset (https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- Total Transactions: 284,807
- Non-Fraud (Class 0): 284,315
- Fraud (Class 1): 492
- Highly imbalanced dataset

Target Variable:
- 0 → Non-Fraud
- 1 → Fraud

---

##  Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Matplotlib
- Seaborn

---

## Final Model Used
### K-Nearest Neighbors (KNN)

Why KNN?
- Good performance on imbalanced dataset after scaling
- Simple and effective classification approach
- Easy to interpret

Important:
- StandardScaler is used (KNN requires scaling)
- Model and scaler are saved separately using Joblib

---


---

## 📈 Model Evaluation
The model is evaluated using:
- Classification Report
- Precision
- Recall
- F1-Score

Due to class imbalance, special focus is given to:
- Fraud class recall
- ROC-AUC score

---

##  Key Learnings
- Handling imbalanced datasets
- Importance of feature scaling for KNN
- Model serialization using Joblib
- Professional ML project structuring

---

##  Future Improvements
- Hyperparameter tuning for K value
- Apply SMOTE for better recall
- Try advanced models (Random Forest, XGBoost)
- Deploy using Flask or Streamlit

---

##  Author
Pratik Kaple  
BSc Computer Science (AI/ML & VR)  


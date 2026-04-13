# 💳 Credit Card Fraud Detection System (CLI-Based)

## 📌 Project Overview

This project is a **Machine Learning-based Credit Card Fraud Detection System** implemented as a **Command-Line Interface (CLI) application**.

The system analyzes transaction patterns and predicts whether a transaction is:

* ✅ Legitimate
* 🚨 Fraudulent

---

## 🧠 Key Features

* Machine Learning model using Logistic Regression
* Handles class imbalance using SMOTE
* User-friendly input system (real-world simulation)
* Fraud probability scoring
* CLI-based interaction
* Real dataset-based training

---

## 📂 Dataset

This project uses the **Credit Card Fraud Detection dataset** from Kaggle.

### Dataset Features:

* `V1–V28`: Anonymized PCA-transformed features
* `Amount`: Transaction amount
* `Class`: Target variable (0 = Legit, 1 = Fraud)

---

## ⚙️ Installation

### 1. Clone the repository

```
git clone <your-repo-link>
cd fraud-detection
```

### 2. Install dependencies

```
pip install -r requirements.txt
```

### 3. Add dataset

Download the dataset from Kaggle and place:

```
creditcard.csv
```

in the project folder.

---

## ▶️ How to Run

```
python fraud_detection_cli.py
```

---

## 🧪 How It Works

1. Loads dataset
2. Preprocesses data (scaling + cleaning)
3. Balances dataset using SMOTE
4. Trains Logistic Regression model
5. Accepts user-friendly inputs:

   * Amount
   * Transaction Type
   * Time of Day
   * Location Risk
   * Device Type
6. Converts inputs into model-compatible format
7. Predicts fraud probability

---

## 📥 Example Input

```
Amount: 8000
Transaction Type: online
Time: night
Location Risk: high
Device: mobile
```

---

## 📤 Example Output

```
🚨 FRAUD DETECTED
Fraud Probability: 0.87
```

---

## ⚠️ Important Note

The dataset contains anonymized features (V1–V28), so a mapping layer is used to simulate real-world inputs. This makes the application more user-friendly but introduces approximation.

---

## 📊 Evaluation Metrics

* Precision
* Recall
* F1-score
* ROC-AUC

---

## 🚀 Future Improvements

* Replace Logistic Regression with XGBoost
* Build web interface (Flask/Streamlit)
* Add real-time fraud monitoring
* Integrate SHAP for explainability
* Deploy as API

---

## 👨‍💻 Author

Hamza Shaikh
---

## 📜 License

This project is for educational and internship purposes.

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    roc_curve
)


# 1. LOAD DATA


data = pd.read_csv("german.data-numeric", sep=r"\s+", header=None)

print("\n=== DATA INFO ===")
print(data.info())

print("\n=== MISSING VALUES ===")
print(data.isnull().sum())

print("\n=== TARGET DISTRIBUTION ===")
print(data.iloc[:, -1].value_counts())


# 2. FEATURE ENGINEERING


X = data.iloc[:, :-1].copy()
y = data.iloc[:, -1].copy()


X.columns = X.columns.astype(str)

# target fix
y = y.replace({2: 0, 1: 1})

# safe feature engineering
X["sum_features"] = X.sum(axis=1)
X["mean_features"] = X.mean(axis=1)
X["std_features"] = X.std(axis=1)

# simple risk proxy (safe division)
X["risk_proxy"] = X.iloc[:, 0] / (X.iloc[:, 1] + 1)


# 3. TRAIN / TEST SPLIT 


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# 4. FEATURE SCALING (FIXED)


scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# 5. MODELS


models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42
    )
}

results = {}


# 6. TRAIN + EVALUATE


for name, model in models.items():
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]

    results[name] = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1": f1_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, y_prob)
    }

    print("\n==============================")
    print("MODEL:", name)
    print("==============================")
    print(classification_report(y_test, y_pred))


# 7. MODEL COMPARISON


print("\n=== FINAL MODEL COMPARISON ===")

for model_name, metrics in results.items():
    print(f"\n{model_name}")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")

# 8. BEST MODEL 


best_model = models["Random Forest"]

y_pred = best_model.predict(X_test_scaled)
y_prob = best_model.predict_proba(X_test_scaled)[:, 1]


# 9. CONFUSION MATRIX


cm = confusion_matrix(y_test, y_pred)

plt.figure()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix - Best Model")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()


# 10. ROC CURVE


fpr, tpr, _ = roc_curve(y_test, y_prob)

plt.figure()
plt.plot(fpr, tpr, label="Model")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.title("ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.show()


# 11. SAMPLE PREDICTION


sample = X_test_scaled[0].reshape(1, -1)

prediction = best_model.predict(sample)
probability = best_model.predict_proba(sample)[0][1]

print("\n=== SAMPLE PREDICTION ===")
print("Predicted Class (1=Good, 0=Bad):", prediction[0])
print("Probability of Good Credit:", round(probability, 4))
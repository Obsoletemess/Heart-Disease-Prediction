# =========================
# 1. IMPORTS
# =========================
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# =========================
# 2. LOAD DATA
# =========================
df = pd.read_csv("heart_disease.csv")

print("\nFirst 5 rows:\n")
print(df.head())

print("\nMissing values:\n")
print(df.isnull().sum())


# =========================
# 3. HANDLE MISSING VALUES 
# =========================
num_cols = df.select_dtypes(include=['float64', 'int64']).columns
cat_cols = df.select_dtypes(include=['object']).columns

for col in num_cols:
    df[col] = df[col].fillna(df[col].mean())

for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

print("\nMissing values after cleaning:\n")
print(df.isnull().sum())


# =========================
# 4. DATA UNDERSTANDING
# =========================
print("\nDataset Info:\n")
print(df.info())

print("\nStatistical Summary:\n")
print(df.describe())


# =========================
# 5. HANDLE CATEGORICAL DATA
# =========================
df = pd.get_dummies(df, drop_first=True)

print("\nAfter Encoding:\n")
print(df.head())


# =========================
# 6. CORRELATION ANALYSIS (SHOW BRIEFLY)
# =========================
plt.figure(figsize=(12,10))
sns.heatmap(df.corr(), cmap='coolwarm')
plt.title("Correlation Heatmap")

plt.show(block=False)
plt.pause(1)
plt.close()


# =========================
# 7. FEATURE & TARGET
# =========================
target_column = df.columns[-1]

X = df.drop(target_column, axis=1)
y = df[target_column]


# =========================
# 8. TRAIN-TEST SPLIT
# =========================
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# =========================
# 8.5 APPLY SMOTE 
# =========================
from imblearn.over_sampling import SMOTE

smote = SMOTE(random_state=42)

X_train, y_train = smote.fit_resample(X_train, y_train)

print("\nAfter SMOTE:")
print(pd.Series(y_train).value_counts())


# =========================
# 9. FEATURE SCALING
# =========================
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("\nReached KNN section\n")


# =========================
# 10. KNN MODEL
# =========================
from sklearn.neighbors import KNeighborsClassifier

knn = KNeighborsClassifier(n_neighbors=5)

knn.fit(X_train, y_train)

y_pred = knn.predict(X_test)


# =========================
# 11. EVALUATION
# =========================
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

print("\nKNN Accuracy:", accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

print("\nClassification Report:\n", classification_report(y_test, y_pred))


# =========================
# 12. FEATURE WEIGHTS (AUTO)
# =========================
correlation = df.corr()[target_column].abs().sort_values(ascending=False)
correlation = correlation.drop(target_column)

weights_list = correlation / correlation.max()
weights = dict(zip(X.columns, weights_list))

print("\nFeature Weights:\n", weights)


# =========================
# 13. CUSTOM DISTANCE
# =========================
def weighted_distance(a, b):
    dist = 0
    for i, col in enumerate(X.columns):
        w = weights[col]
        dist += w * (a[i] - b[i])**2
    return np.sqrt(dist)


# =========================
# 14. CUSTOM KNN
# =========================
def custom_knn(X_train, y_train, X_test, k=5):
    predictions = []

    for test_point in X_test:
        distances = []

        for i, train_point in enumerate(X_train):
            d = weighted_distance(test_point, train_point)
            distances.append((d, y_train.iloc[i]))

        distances.sort(key=lambda x: x[0])
        neighbors = distances[:k]

        labels = [label for _, label in neighbors]
        prediction = max(set(labels), key=labels.count)

        predictions.append(prediction)

    return predictions


# =========================
# 15. CUSTOM KNN EVALUATION
# =========================
print("\nRunning Custom KNN...\n")

# Reduced data for speed
X_small = X_train[:1000]
y_small = y_train[:1000]

y_pred_custom = custom_knn(X_small, y_small, X_test[:200], k=5)

print("Custom KNN Accuracy:", accuracy_score(y_test[:200], y_pred_custom))

print("\nConfusion Matrix:\n", confusion_matrix(y_test[:200], y_pred_custom))

print("\nClassification Report:\n", classification_report(y_test[:200], y_pred_custom))

# =========================
# 16. RANDOM FOREST MODEL
# =========================
from sklearn.ensemble import RandomForestClassifier

rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf.fit(X_train, y_train)

y_pred_rf = rf.predict(X_test)

# =========================
# 17. RANDOM FOREST EVALUATION
# =========================
print("\nRandom Forest Results:\n")

print("Accuracy:", accuracy_score(y_test, y_pred_rf))

print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred_rf))

print("\nClassification Report:\n", classification_report(y_test, y_pred_rf))

# =========================
# 18. XGBOOST MODEL
# =========================
from xgboost import XGBClassifier

xgb = XGBClassifier(
    use_label_encoder=False,
    eval_metric='logloss',
    random_state=42
)

xgb.fit(X_train, y_train)

y_pred_xgb = xgb.predict(X_test)

# =========================
# 19. XGBOOST EVALUATION
# =========================
print("\nXGBoost Results:\n")

print("Accuracy:", accuracy_score(y_test, y_pred_xgb))

print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred_xgb))

print("\nClassification Report:\n", classification_report(y_test, y_pred_xgb))

# =========================
# 20. MODEL COMPARISON
# =========================
print("\n=== FINAL COMPARISON ===\n")

print(f"KNN Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(f"Random Forest Accuracy: {accuracy_score(y_test, y_pred_rf):.4f}")
print(f"XGBoost Accuracy: {accuracy_score(y_test, y_pred_xgb):.4f}")


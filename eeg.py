import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

from xgboost import XGBClassifier
import joblib


DATA_PATH = "EEG\emotions.csv"

df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)


y = df["label"]
X = df.drop(columns=["label"])

encoder = LabelEncoder()
y = encoder.fit_transform(y)



X = X.replace([np.inf, -np.inf], np.nan)
X = X.fillna(X.mean())



X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)



scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)



pca = PCA(n_components=0.95)

X_train = pca.fit_transform(X_train)
X_test = pca.transform(X_test)

print("Reduced features:", X_train.shape[1])



model = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.05,
    eval_metric="logloss"
)

model.fit(X_train, y_train)



y_pred = model.predict(X_test)



accuracy = accuracy_score(y_test, y_pred)
print("\nAccuracy:", accuracy * 100)



print("\nClassification Report:")
print(classification_report(y_test, y_pred))



cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d")

plt.title("EEG Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

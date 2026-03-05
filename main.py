import pandas as pd
import numpy as np
import os
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from sklearn.svm import SVC
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.naive_bayes import GaussianNB

all_results = []

def load_tabular(path, label_col, drop_cols=None):

    df = pd.read_csv(path)

    y = df[label_col]
    X = df.drop(columns=[label_col] + (drop_cols or []))

    encoder = LabelEncoder()
    y = encoder.fit_transform(y.astype(str))

    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.mean())

    return X.values, y


def load_images(folder, class_names=None):

    X, y = [], []

    if class_names is None:
        class_names = sorted(os.listdir(folder))

    for label, cls in enumerate(class_names):

        class_path = os.path.join(folder, cls)

        for img_name in os.listdir(class_path):

            img_path = os.path.join(class_path, img_name)

            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue

            img = cv2.resize(img, (64, 64))
            X.append(img.flatten())
            y.append(label)

    return np.array(X), np.array(y), class_names


def train_models(X_train, y_train, dataset_name,
                 X_test=None, y_test=None):

    global all_results

    print("\nDataset:", dataset_name)

    if X_test is None or y_test is None:
        X_train, X_test, y_train, y_test = train_test_split(
            X_train, y_train,
            test_size=0.2,
            random_state=42,
            stratify=y_train
        )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    pca = PCA(n_components=0.95)
    X_train = pca.fit_transform(X_train)
    X_test = pca.transform(X_test)

    print("Features after PCA:", X_train.shape[1])

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),

        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=None
        ),

        "SVM (RBF Kernel)": SVC(
            kernel="rbf",
            probability=True
        ),

        "Gradient Boosting": GradientBoostingClassifier(),

        "Naive Bayes": GaussianNB(),

        "Neural Network (MLP)": MLPClassifier(
            hidden_layer_sizes=(256,128,64),
            activation="relu",
            max_iter=400
        ),

        "XGBoost": XGBClassifier(
            eval_metric="logloss",
            n_estimators=300
        )
    }

    results = []

    for name, model in models.items():

        print(f"Training {name}...")

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="weighted")
        rec = recall_score(y_test, y_pred, average="weighted")
        f1 = f1_score(y_test, y_pred, average="weighted")

        results.append([name, acc, prec, rec, f1])

        all_results.append({
            "Dataset": dataset_name,
            "Model": name,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1-score": f1
        })

    results_df = pd.DataFrame(
        results,
        columns=["Model", "Accuracy", "Precision", "Recall", "F1-score"]
    )

    print("\nRESULT COMPARISON:")
    print(results_df)


# EEG
X_eeg, y_eeg = load_tabular(
    "EEG/emotions.csv",
    label_col="label"
)

# Voice
X_voice, y_voice = load_tabular(
    "voice/parkinsons.data",
    label_col="status",
    drop_cols=["name"]
)

# Spiral Images (TRAIN + TEST)
X_img_train, y_img_train, classes = load_images(
    "Drawing/spiral/training"
)

X_img_test, y_img_test, _ = load_images(
    "Drawing/spiral/testing",
    class_names=classes
)


train_models(X_eeg, y_eeg, "EEG Emotion Dataset")
train_models(X_voice, y_voice, "Voice Parkinson Dataset")

train_models(
    X_img_train,
    y_img_train,
    "Spiral Drawing Dataset",
    X_img_test,
    y_img_test
)


results_df = pd.DataFrame(all_results)

print("\nFinal Combined Results:")
print(results_df)


plt.figure(figsize=(10,6))
sns.barplot(data=results_df, x="Model", y="Accuracy", hue="Dataset")
plt.title("Accuracy Comparison")
plt.xticks(rotation=20)
plt.tight_layout()
plt.show()

plt.figure(figsize=(10,6))
sns.barplot(data=results_df, x="Model", y="Precision", hue="Dataset")
plt.title("Precision Comparison")
plt.xticks(rotation=20)
plt.tight_layout()
plt.show()

plt.figure(figsize=(10,6))
sns.barplot(data=results_df, x="Model", y="Recall", hue="Dataset")
plt.title("Recall Comparison")
plt.xticks(rotation=20)
plt.tight_layout()
plt.show()

plt.figure(figsize=(10,6))
sns.barplot(data=results_df, x="Model", y="F1-score", hue="Dataset")
plt.title("F1-score Comparison")
plt.xticks(rotation=20)
plt.tight_layout()
plt.show()

pivot = results_df.pivot(index="Model", columns="Dataset", values="Accuracy")

plt.figure(figsize=(8,5))
sns.heatmap(pivot, annot=True, cmap="viridis")
plt.title("Model vs Dataset Accuracy Heatmap")
plt.show()
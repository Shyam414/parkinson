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
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier

import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image

all_results = []

# -------------------------------
# LOAD TABULAR DATA
# -------------------------------
def load_tabular(path, label_col, drop_cols=None):
    df = pd.read_csv(path)

    y = df[label_col]
    X = df.drop(columns=[label_col] + (drop_cols or []))

    encoder = LabelEncoder()
    y = encoder.fit_transform(y.astype(str))

    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.mean())

    return X.values, y


# -------------------------------
# CNN FEATURE EXTRACTOR
# -------------------------------
def get_cnn_model():
    model = models.resnet18(pretrained=True)
    model.fc = nn.Identity()
    model.eval()
    return model


def extract_cnn_features(folder, class_names=None):
    model = get_cnn_model()

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    X, y = [], []

    if class_names is None:
        class_names = sorted(os.listdir(folder))

    for label, cls in enumerate(class_names):
        class_path = os.path.join(folder, cls)

        for img_name in os.listdir(class_path):
            img_path = os.path.join(class_path, img_name)

            try:
                img = Image.open(img_path).convert("RGB")
            except:
                continue

            img = transform(img).unsqueeze(0)

            with torch.no_grad():
                features = model(img).squeeze().numpy()

            X.append(features)
            y.append(label)

    return np.array(X), np.array(y), class_names


# -------------------------------
# TRAIN MODELS
# -------------------------------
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

    n_components = min(100, X_train.shape[0], X_train.shape[1])
    pca = PCA(n_components=n_components)
    X_train = pca.fit_transform(X_train)
    X_test = pca.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=300),
        "SVM": SVC(kernel="rbf", probability=True),
        "Gradient Boosting": GradientBoostingClassifier(),
        "Naive Bayes": GaussianNB(),
        "MLP": MLPClassifier(hidden_layer_sizes=(256,128,64), max_iter=400),
        "XGBoost": XGBClassifier(eval_metric="logloss", n_estimators=300)
    }

    for name, model in models.items():
        print(f"Training {name}...")

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        all_results.append({
            "Dataset": dataset_name,
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, average="weighted"),
            "Recall": recall_score(y_test, y_pred, average="weighted"),
            "F1-score": f1_score(y_test, y_pred, average="weighted")
        })


# -------------------------------
# UNIFIED PREPROCESS
# -------------------------------
def preprocess_for_unify(X, target_dim=50):
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    n_components = min(target_dim, X.shape[0], X.shape[1])
    pca = PCA(n_components=n_components)
    X = pca.fit_transform(X)

    if X.shape[1] < target_dim:
        pad = target_dim - X.shape[1]
        X = np.hstack([X, np.zeros((X.shape[0], pad))])

    return X


# -------------------------------
# LOAD DATA
# -------------------------------
X_eeg, y_eeg = load_tabular("EEG/emotions.csv", "label")
X_voice, y_voice = load_tabular("voice/parkinsons.data", "status", ["name"])

X_img_train, y_img_train, classes = extract_cnn_features("Drawing/spiral/training")
X_img_test, y_img_test, _ = extract_cnn_features("Drawing/spiral/testing", classes)


# -------------------------------
# TRAIN EACH DATASET (VALID COMPARISON)
# -------------------------------
train_models(X_eeg, y_eeg, "EEG")
train_models(X_voice, y_voice, "Voice")
train_models(X_img_train, y_img_train, "Spiral Drawing Dataset", X_img_test, y_img_test)


# -------------------------------
# UNIFIED MODEL (SEPARATE)
# -------------------------------
print("\n===== UNIFIED (MULTIMODAL PIPELINE) =====")

X_eeg_p = preprocess_for_unify(X_eeg)
X_voice_p = preprocess_for_unify(X_voice)
X_img_p = preprocess_for_unify(X_img_train)

id_eeg = np.zeros(len(X_eeg_p))
id_voice = np.ones(len(X_voice_p))
id_img = np.full(len(X_img_p), 2)

X_combined = np.vstack([X_eeg_p, X_voice_p, X_img_p])
y_combined = np.hstack([y_eeg, y_voice, y_img_train])

ids = np.hstack([id_eeg, id_voice, id_img]).reshape(-1,1)
X_combined = np.hstack([X_combined, ids])

train_models(X_combined, y_combined, "Unified")


# RESULTS
results_df = pd.DataFrame(all_results)

# Rename for clarity
results_df["Dataset"] = results_df["Dataset"].replace({
    "EEG": "EEG Dataset",
    "Voice": "Voice Dataset",
    "Image": "Image Dataset",
    "Unified": "Unified Dataset"
})

print("\n================ FINAL RESULTS (DATASET-WISE) ================\n")

# 🔹 Print results per dataset
for ds in results_df["Dataset"].unique():
    print(f"\n===== {ds.upper()} =====\n")
    
    df_ds = results_df[results_df["Dataset"] == ds]
    df_ds = df_ds.sort_values(by="Accuracy", ascending=False)
    
    print(df_ds[["Model", "Accuracy", "Precision", "Recall", "F1-score"]].to_string(index=False))


# PLOTS (PER DATASET)
for ds in results_df["Dataset"].unique():
    df_ds = results_df[results_df["Dataset"] == ds]

    plt.figure(figsize=(8,5))
    sns.barplot(data=df_ds, x="Model", y="Accuracy")
    plt.title(f"{ds} - Model Comparison")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.show()


# FINAL DATASET COMPARISON (ONLY 3 DATASETS)
print("\n================ FINAL DATASET COMPARISON ================\n")

# Exclude Unified (not part of comparison)
df_compare = results_df[results_df["Dataset"] != "Unified Dataset"]

#  Best model per dataset
best_per_dataset = df_compare.loc[
    df_compare.groupby("Dataset")["Accuracy"].idxmax()
]

# Sort by accuracy
best_per_dataset = best_per_dataset.sort_values(by="Accuracy", ascending=False)

print(best_per_dataset[["Dataset", "Model", "Accuracy"]].to_string(index=False))


# PLOT: DATASET COMPARISON
plt.figure(figsize=(6,4))
sns.barplot(data=best_per_dataset, x="Dataset", y="Accuracy")
plt.title("Best Model Accuracy per Dataset")
plt.tight_layout()
plt.show()


# UNIFIED DATASET RESULT (SEPARATE)
print("\n================ UNIFIED DATASET (MULTIMODAL PIPELINE) ================\n")

df_unified = results_df[results_df["Dataset"] == "Unified Dataset"]
df_unified = df_unified.sort_values(by="Accuracy", ascending=False)

print(df_unified[["Model", "Accuracy", "Precision", "Recall", "F1-score"]].to_string(index=False))

# Best unified model
best_unified = df_unified.iloc[0]

print("\n Best Unified Model:")
print(f"Model: {best_unified['Model']}")
print(f"Accuracy: {best_unified['Accuracy']:.4f}")
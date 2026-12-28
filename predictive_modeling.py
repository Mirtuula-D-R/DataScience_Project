"""
Predictive Modeling Using Machine Learning
Supervised classification: Logistic Regression vs Decision Tree vs Random Forest.
Dataset: Breast Cancer Wisconsin (built into scikit-learn, no download needed).
To use your own data, replace load_data() with pd.read_csv(...) and set the target column.
"""
import matplotlib
matplotlib.use("Agg")  # remove this line if you want plt.show() windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, auc,
                             classification_report, f1_score, precision_score,
                             recall_score, roc_curve)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42


def load_data():
    data = load_breast_cancer(as_frame=True)
    return data.data, data.target, list(data.target_names)


def main():
    # 1. Load and inspect
    X, y, class_names = load_data()
    print(f"Samples: {X.shape[0]}, Features: {X.shape[1]}")
    print("Class balance:\n", y.value_counts().rename(index=dict(enumerate(class_names))), "\n")
    print("Missing values:", int(X.isna().sum().sum()), "\n")

    # 2. Train/test split (stratified keeps class ratio equal in both sets)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)

    # 3. Define models (scaling only matters for Logistic Regression)
    models = {
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
    }

    # 4. Train, evaluate
    results, fitted = [], {}
    for name, model in models.items():
        cv = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy")
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, proba)
        fitted[name] = (model, pred, fpr, tpr)
        results.append({
            "Model": name,
            "CV Acc (mean)": cv.mean(),
            "Test Acc": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred),
            "Recall": recall_score(y_test, pred),
            "F1": f1_score(y_test, pred),
            "ROC AUC": auc(fpr, tpr),
        })

    summary = pd.DataFrame(results).set_index("Model").round(4)
    print("=== Model comparison ===")
    print(summary, "\n")

    best_name = summary["ROC AUC"].idxmax()
    print(f"Best model by ROC AUC: {best_name}\n")
    print(classification_report(y_test, fitted[best_name][1], target_names=class_names))

    # 5. Confusion matrices
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (name, (_, pred, _, _)) in zip(axes, fitted.items()):
        ConfusionMatrixDisplay.from_predictions(
            y_test, pred, display_labels=class_names, cmap="Blues", ax=ax, colorbar=False)
        ax.set_title(name)
    plt.tight_layout()
    plt.savefig("confusion_matrices.png", dpi=150)
    plt.close()

    # 6. ROC curves
    plt.figure(figsize=(6, 5))
    for name, (_, _, fpr, tpr) in fitted.items():
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc(fpr, tpr):.3f})")
    plt.plot([0, 1], [0, 1], "k--", label="Random guess")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("roc_curves.png", dpi=150)
    plt.close()

    # 7. Random Forest feature importance (top 10)
    rf = fitted["Random Forest"][0]
    imp = pd.Series(rf.feature_importances_, index=X.columns).nlargest(10)[::-1]
    plt.figure(figsize=(7, 5))
    imp.plot(kind="barh", color="steelblue")
    plt.title("Random Forest: Top 10 Features")
    plt.tight_layout()
    plt.savefig("feature_importance.png", dpi=150)
    plt.close()

    print("\nSaved: confusion_matrices.png, roc_curves.png, feature_importance.png")


if __name__ == "__main__":
    main()

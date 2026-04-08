from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple, cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import BaseEstimator
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


sns.set_theme(style="whitegrid")


@dataclass
class WorkflowResult:
    cleaned_data: pd.DataFrame
    comparison: pd.DataFrame
    best_model_name: str
    best_model: Pipeline
    test_metrics: Dict[str, float]
    y_test: pd.Series
    y_pred: np.ndarray
    y_score: np.ndarray


def load_dataset(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    cleaned.columns = cleaned.columns.str.strip()

    for column in cleaned.columns:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    cleaned = cleaned.replace([np.inf, -np.inf], np.nan)
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    return cleaned


def split_features_target(df: pd.DataFrame, target_column: str = "target", test_size: float = 0.2,
    random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    X = df.drop(columns=target_column)
    y = df[target_column]
    split_result = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
    return cast(Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series], split_result)


def plot_eda(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    sns.countplot(data=df, x="target", color="#4C72B0", ax=axes[0])
    axes[0].set_title("Target Distribution")
    axes[0].set_xlabel("Heart Disease")
    axes[0].set_ylabel("Count")
    axes[0].set_xticks([0, 1])
    axes[0].set_xticklabels(["No", "Yes"])

    sns.heatmap(df.corr(numeric_only=True), cmap="coolwarm", center=0, ax=axes[1], cbar_kws={"shrink": 0.8})
    axes[1].set_title("Feature Correlation")

    plt.tight_layout()


def plot_feature_distributions(df: pd.DataFrame, features: Tuple[str, ...] = ("age", "thalach", "chol")) -> None:
    fig, axes = plt.subplots(1, len(features), figsize=(6 * len(features), 5))
    axes = np.atleast_1d(axes)

    for feature, axis in zip(features, axes):
        sns.boxplot(data=df, x="target", y=feature, color="#86bc86", ax=axis)
        axis.set_title(f"{feature} by Target")
        axis.set_xlabel("Heart Disease")
        axis.set_ylabel(feature)
        axis.set_xticks([0, 1])
        axis.set_xticklabels(["No", "Yes"])

    plt.tight_layout()


def build_candidate_models(random_state: int = 42) -> Dict[str, BaseEstimator]:
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=random_state),
        "KNN": KNeighborsClassifier(n_neighbors=7),
        "SVC": SVC(kernel="rbf", probability=True, random_state=random_state),
        "Decision Tree": DecisionTreeClassifier(random_state=random_state),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=random_state),
        "Gradient Boosting": GradientBoostingClassifier(random_state=random_state),
    }


def compare_models(X_train: pd.DataFrame, y_train: pd.Series, random_state: int = 42) -> Tuple[pd.DataFrame, Dict[str, Pipeline]]:
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    models = build_candidate_models(random_state=random_state)
    pipelines: Dict[str, Pipeline] = {}
    rows = []

    for name, estimator in models.items():
        pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", estimator),
            ]
        )
        results = cross_validate(pipeline, X_train, y_train, cv=5, scoring=scoring, n_jobs=-1)
        pipelines[name] = pipeline
        rows.append(
            {
                "model": name,
                "accuracy": results["test_accuracy"].mean(),
                "precision": results["test_precision"].mean(),
                "recall": results["test_recall"].mean(),
                "f1": results["test_f1"].mean(),
                "roc_auc": results["test_roc_auc"].mean(),
            }
        )

    comparison = pd.DataFrame(rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)
    return comparison, pipelines


def plot_model_comparison(comparison: pd.DataFrame) -> None:
    metrics_to_plot = comparison.set_index("model")[["accuracy", "precision", "recall", "f1", "roc_auc"]]
    plt.figure(figsize=(12, 6))
    sns.heatmap(metrics_to_plot, annot=True, fmt=".3f", cmap="YlGnBu", linewidths=0.5)
    plt.title("Cross-Validated Model Comparison")
    plt.ylabel("Model")
    plt.xlabel("Metric")
    plt.tight_layout()


def train_best_model(comparison: pd.DataFrame, pipelines: Dict[str, Pipeline], X_train: pd.DataFrame,
                     y_train: pd.Series) -> Tuple[str, Pipeline]:
    best_model_name = str(comparison.loc[comparison["roc_auc"].idxmax(), "model"])
    best_model = pipelines[best_model_name]
    best_model.fit(X_train, y_train)
    return best_model_name, best_model


def evaluate_model(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    y_pred = np.asarray(model.predict(X_test))

    model_step = model.named_steps["model"]
    if hasattr(model_step, "predict_proba"):
        y_score = np.asarray(model.predict_proba(X_test)[:, 1])
    else:
        y_score = np.asarray(model.decision_function(X_test))

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_score),
    }
    return metrics, y_pred, y_score


def plot_evaluation(y_test: pd.Series, y_pred: np.ndarray, y_score: np.ndarray, model_name: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
        display_labels=["No Disease", "Disease"],
        cmap="Blues",
        ax=axes[0],
        colorbar=False,
    )
    axes[0].set_title(f"Confusion Matrix - {model_name}")

    fpr, tpr, _ = roc_curve(y_test, y_score)
    axes[1].plot(fpr, tpr, label=f"ROC AUC")
    axes[1].plot([0, 1], [0, 1], linestyle="--", color="gray")
    axes[1].set_title("ROC Curve")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].legend(loc="lower right")

    plt.tight_layout()


def plot_feature_importance(model: Pipeline, feature_names: pd.Index | list[str]) -> None:
    final_estimator = model.named_steps["model"]

    if hasattr(final_estimator, "feature_importances_"):
        importance_df = pd.DataFrame(
            {
                "feature": feature_names,
                "importance": final_estimator.feature_importances_,
            }
        ).sort_values("importance", ascending=False)

        plt.figure(figsize=(10, 6))
        sns.barplot(data=importance_df.head(10), x="importance", y="feature", color="#4C72B0")
        plt.title(f"Top Feature Importances - {type(final_estimator).__name__}")
        plt.xlabel("Importance")
        plt.ylabel("Feature")
        plt.tight_layout()
        return

    if hasattr(final_estimator, "coef_"):
        coef_df = pd.DataFrame(
            {
                "feature": feature_names,
                "coefficient": final_estimator.coef_.ravel(),
            }
        ).assign(abs_coefficient=lambda frame: frame["coefficient"].abs())
        coef_df = coef_df.sort_values("abs_coefficient", ascending=False)

        plt.figure(figsize=(10, 6))
        sns.barplot(data=coef_df.head(10), x="coefficient", y="feature", color="#4C72B0")
        plt.title(f"Top Coefficients - {type(final_estimator).__name__}")
        plt.xlabel("Coefficient")
        plt.ylabel("Feature")
        plt.tight_layout()


def run_workflow(data_path: str, target_column: str = "target", random_state: int = 42) -> WorkflowResult:
    raw = load_dataset(data_path)
    cleaned = clean_dataset(raw)
    X_train, X_test, y_train, y_test = split_features_target(cleaned, target_column=target_column, random_state=random_state)
    comparison, pipelines = compare_models(X_train, y_train, random_state=random_state)
    best_model_name, best_model = train_best_model(comparison, pipelines, X_train, y_train)
    test_metrics, y_pred, y_score = evaluate_model(best_model, X_test, y_test)

    return WorkflowResult(
        cleaned_data=cleaned,
        comparison=comparison,
        best_model_name=best_model_name,
        best_model=best_model,
        test_metrics=test_metrics,
        y_test=y_test,
        y_pred=y_pred,
        y_score=y_score,
    )


def main() -> None:
    data_path = r"c:\Users\user\OneDrive\Desktop\heart.csv"
    result = run_workflow(data_path)

    print("Cleaned dataset shape:", result.cleaned_data.shape)
    print("\nModel comparison:\n")
    print(result.comparison.to_string(index=False))
    print(f"\nBest model: {result.best_model_name}")
    print("\nTest metrics:")
    for metric_name, metric_value in result.test_metrics.items():
        print(f"{metric_name}: {metric_value:.3f}")


if __name__ == "__main__":
    main()

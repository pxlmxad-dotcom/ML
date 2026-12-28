from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
)
def main(output_dir: str = "outputs") -> None:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    # 1. Load Wine Dataset (178 samples, 13 chemical features, 3 cultivars)
    wine = load_wine(as_frame=True)
    X = wine.data.copy()
    y = wine.target.copy()
    class_names = list(wine.target_names)
    # Train / Test Split (stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    # 2. Raw KNN vs. Scaled KNN (proving why scaling matters for distance-based models)
    raw_knn = KNeighborsClassifier(n_neighbors=5, metric="euclidean")
    raw_knn.fit(X_train, y_train)
    raw_pred = raw_knn.predict(X_test)
    scaled_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=5, metric="euclidean")),
    ])
    scaled_pipe.fit(X_train, y_train)
    scaled_pred = scaled_pipe.predict(X_test)
    print("=== Scaling Impact (k=5, Euclidean) ===")
    print(f"Raw KNN Accuracy      : {accuracy_score(y_test, raw_pred):.4f}")
    print(f"Scaled KNN Accuracy   : {accuracy_score(y_test, scaled_pred):.4f}")
    print(f"Scaled KNN Macro F1   : {f1_score(y_test, scaled_pred, average='macro'):.4f}\n")
    # 3. Hyperparameter Grid Search via Stratified 5-Fold CV
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    k_values = [1, 3, 5, 7, 9, 11, 15]
    configs = [
        ("euclidean", "uniform"),
        ("euclidean", "distance"),
        ("manhattan", "distance"),
    ]
    results = []
    best_score = -1.0
    best_config = None
    cv_curves = {}
    for metric, weights in configs:
        means = []
        for k in k_values:
            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("knn", KNeighborsClassifier(n_neighbors=k, metric=metric, weights=weights)),
            ])
            scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_macro")
            mean_f1 = float(scores.mean())
            means.append(mean_f1)
            results.append({
                "metric": metric,
                "weights": weights,
                "k": k,
                "cv_f1_macro_mean": round(mean_f1, 4),
                "cv_f1_macro_std": round(float(scores.std()), 4),
            })
            if mean_f1 > best_score:
                best_score = mean_f1
                best_config = (k, metric, weights)
        cv_curves[f"{metric} ({weights})"] = means
    results_df = pd.DataFrame(results).sort_values(
        by="cv_f1_macro_mean", ascending=False
    )
    results_df.to_csv(out_path / "knn_cv_results.csv", index=False)
    best_k, best_metric, best_weights = best_config
    print(f"Best CV Config: k={best_k}, metric={best_metric}, weights={best_weights} (Macro F1={best_score:.4f})\n")
    # 4. Final Evaluation on Hold-out Test Set
    best_model = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=best_k, metric=best_metric, weights=best_weights)),
    ])
    best_model.fit(X_train, y_train)
    y_pred = best_model.predict(X_test)
    print("=== Final Test Report ===")
    print(classification_report(y_test, y_pred, target_names=class_names, digits=4))
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Sommelier KNN Confusion Matrix (k={best_k}, {best_metric})")
    plt.tight_layout()
    plt.savefig(out_path / "confusion_matrix.png", dpi=200)
    plt.close(fig)
    # Plot k-tuning curve
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for label, vals in cv_curves.items():
        ax.plot(k_values, vals, marker="o", label=label)
    ax.set_xlabel("k (Number of Neighbors)")
    ax.set_ylabel("5-Fold CV Macro F1-score")
    ax.set_title("KNN Hyperparameter Tuning (StandardScaler)")
    ax.set_xticks(k_values)
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_path / "k_tuning_curve.png", dpi=200)
    plt.close(fig)
    # 5. Creative Ablation: Feature Stress Test (drop visual/color features)
    color_cols = [c for c in ["color_intensity", "hue"] if c in X.columns]
    ablation_sets = {
        "All 13 features": list(X.columns),
        "Without color (Aroma/Chem stress test)": [c for c in X.columns if c not in color_cols],
    }
    print("=== Feature Stress Test (Ablation) ===")
    for name, cols in ablation_sets.items():
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("knn", KNeighborsClassifier(n_neighbors=best_k, metric=best_metric, weights=best_weights)),
        ])
        pipe.fit(X_train[cols], y_train)
        pred_ab = pipe.predict(X_test[cols])
        print(
            f"{name:40s} | Acc={accuracy_score(y_test, pred_ab):.4f} "
            f"| Macro F1={f1_score(y_test, pred_ab, average='macro'):.4f}"
        )
    # 6. Sample "Sommelier Matcher" prediction helper
    sample_idx = X_test.index[:3]
    sample_probs = best_model.predict_proba(X_test.loc[sample_idx])
    print("\n=== Sample Sommelier Predictions ===")
    for idx, probs in zip(sample_idx, sample_probs):
        pred_cls = class_names[int(np.argmax(probs))]
        true_cls = class_names[int(y.loc[idx])]
        conf = float(np.max(probs))
        print(f"Sample #{idx}: Pred={pred_cls} (conf={conf:.2f}) | True={true_cls}")
if __name__ == "__main__":
    main()
 

import sys
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
   ConfusionMatrixDisplay,
   accuracy_score,
   classification_report,
   confusion_matrix,
   f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

def run_from_csv(csv_path: str, target_col: str, output_dir: str = "outputs_csv") -> None:
   out_path = Path(output_dir)
   out_path.mkdir(parents=True, exist_ok=True)
   df = pd.read_csv(csv_path)
   if target_col not in df.columns:
       raise ValueError(
           f"ไม่พบคอลัมน์เป้าหมาย '{target_col}' ในไฟล์ CSV (คอลัมน์ที่มี: {list(df.columns)})"
       )
   # ลบแถวที่ไม่มีคำตอบ แล้วแยกฟีเจอร์ตัวเลขอัตโนมัติ
   df = df.dropna(subset=[target_col])
   y = df[target_col].astype(str)
   X = df.drop(columns=[target_col]).select_dtypes(include="number")
   if X.empty:
       raise ValueError("ไม่พบคอลัมน์ตัวเลขสำหรับใช้เทรนโมเดล")
   # ตรวจว่ามีจำนวนตัวอย่างต่อคลาสพอสำหรับ Stratified split & 5-Fold CV หรือไม่
   class_counts = y.value_counts()
   min_count = int(class_counts.min())
   if min_count < 6:
       raise ValueError(
           f"บางคลาสมีจำนวนน้อยเกินไปสำหรับ Stratified Split + 5-Fold CV: {class_counts.to_dict()}"
       )
   X_train, X_test, y_train, y_test = train_test_split(
       X, y, test_size=0.25, random_state=42, stratify=y
   )
   cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
   k_values = [1, 3, 5, 7, 9, 11]
   configs = [
       ("euclidean", "uniform"),
       ("euclidean", "distance"),
       ("manhattan", "distance"),
   ]
   results = []
   best_score = -1.0
   best_cfg = None
   for metric, weights in configs:
       for k in k_values:
           pipe = Pipeline(
               [
                   ("imputer", SimpleImputer(strategy="median")),
                   ("scaler", StandardScaler()),
                   (
                       "knn",
                       KNeighborsClassifier(
                           n_neighbors=k, metric=metric, weights=weights
                       ),
                   ),
               ]
           )
           scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_macro")
           mean_f1 = float(scores.mean())
           results.append(
               {
                   "metric": metric,
                   "weights": weights,
                   "k": k,
                   "cv_f1_macro_mean": round(mean_f1, 4),
                   "cv_f1_macro_std": round(float(scores.std()), 4),
               }
           )
           if mean_f1 > best_score:
               best_score = mean_f1
               best_cfg = (k, metric, weights)
   results_df = pd.DataFrame(results).sort_values("cv_f1_macro_mean", ascending=False)
   results_df.to_csv(out_path / "knn_cv_results.csv", index=False)
   best_k, best_metric, best_weights = best_cfg
   print(
       f"Best CV Config: k={best_k}, metric={best_metric}, weights={best_weights} "
       f"(Macro F1={best_score:.4f})"
   )
   best_model = Pipeline(
       [
           ("imputer", SimpleImputer(strategy="median")),
           ("scaler", StandardScaler()),
           (
               "knn",
               KNeighborsClassifier(
                   n_neighbors=best_k, metric=best_metric, weights=best_weights
               ),
           ),
       ]
   )
   best_model.fit(X_train, y_train)
   y_pred = best_model.predict(X_test)
   test_acc = accuracy_score(y_test, y_pred)
   test_f1 = f1_score(y_test, y_pred, average="macro")
   print(f"Test Accuracy: {test_acc:.4f} | Macro F1: {test_f1:.4f}")
   print(classification_report(y_test, y_pred, digits=4))
   labels = sorted(y.unique())
   cm = confusion_matrix(y_test, y_pred, labels=labels)
   disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
   fig, ax = plt.subplots(figsize=(6, 5))
   disp.plot(ax=ax, cmap="Blues", colorbar=False)
   ax.set_title(f"KNN Confusion Matrix (k={best_k}, {best_metric})")
   plt.tight_layout()
   plt.savefig(out_path / "confusion_matrix.png", dpi=200)
   plt.close(fig)
   print(f"บันทึกผลลัพธ์ไว้ที่: {out_path.resolve()}")

if __name__ == "__main__":
   if len(sys.argv) < 3:
       print("วิธีใช้: python sommelier_knn_csv.py <path_to_csv> <target_column>")
       sys.exit(1)
   run_from_csv(sys.argv[1], sys.argv[2])
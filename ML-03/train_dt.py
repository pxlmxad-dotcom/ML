from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_wine  # เปลี่ยนเป็น load_iris ได้หากต้องการ
from sklearn.metrics import (
   ConfusionMatrixDisplay,
   accuracy_score,
   classification_report,
   confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
BASE_DIR = Path("outputs").resolve().parent.parent
OUT_DIR = BASE_DIR / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
# 1. โหลดข้อมูลและแบ่ง Train / Test (แบบ Stratified เพื่อคงสัดส่วนทั้ง 3 คลาส)
data = load_wine()
X, y = data.data, data.target
X_train, X_test, y_train, y_test = train_test_split(
   X, y, test_size=0.2, random_state=42, stratify=y
)
# 2. ทดสอบ max_depth เพื่อเปรียบเทียบ Overfitting vs Underfitting
depths = [1, 2, 3, 4, 5, None]
labels = [str(d) for d in depths]
train_accs, test_accs = [], []
print(f"{'max_depth':>9} | {'Train Acc':>9} | {'Test Acc':>8}")
print("-" * 34)
for d in depths:
   clf = DecisionTreeClassifier(max_depth=d, random_state=42)
   clf.fit(X_train, y_train)
   tr_acc = accuracy_score(y_train, clf.predict(X_train))
   te_acc = accuracy_score(y_test, clf.predict(X_test))
   train_accs.append(tr_acc)
   test_accs.append(te_acc)
   print(f"{str(d):>9} | {tr_acc:>9.4f} | {te_acc:>8.4f}")
# เซฟกราฟเทียบ Train vs Test Accuracy
plt.figure(figsize=(8, 4.5))
plt.plot(labels, train_accs, marker="o", label="Train Accuracy")
plt.plot(labels, test_accs, marker="s", label="Test Accuracy")
plt.title("Decision Tree: Train vs Test Accuracy by max_depth")
plt.xlabel("max_depth")
plt.ylabel("Accuracy")
plt.ylim(0.5, 1.05)
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend()
plt.tight_layout()
plt.savefig(OUT_DIR / "depth_comparison.png", dpi=200)
plt.close()
# 3. เลือกโมเดลที่ Test Accuracy สูงสุด (และ gap น้อยสุด) มาประเมินละเอียด
best_idx = int(np.argmax(test_accs))
best_depth = depths[best_idx]
best_model = DecisionTreeClassifier(max_depth=best_depth, random_state=42)
best_model.fit(X_train, y_train)
y_pred = best_model.predict(X_test)
print(f"\nBest max_depth: {best_depth}")
print(classification_report(y_test, y_pred, target_names=data.target_names, digits=4))
# เซฟ Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=data.target_names)
fig, ax = plt.subplots(figsize=(6, 5))
disp.plot(ax=ax, cmap="Blues", colorbar=False)
plt.title(f"Confusion Matrix (max_depth={best_depth})")
plt.tight_layout()
plt.savefig(OUT_DIR / "confusion_matrix.png", dpi=200)
plt.close()
# เซฟแผนภาพต้นไม้ตัดสินใจ (plot_tree)
plt.figure(figsize=(18, 9))
plot_tree(
   best_model,
   feature_names=data.feature_names,
   class_names=data.target_names,
   filled=True,
   rounded=True,
   fontsize=9,
)
plt.title(f"Decision Tree Visualization (max_depth={best_depth})")
plt.tight_layout()
plt.savefig(OUT_DIR / "tree_plot.png", dpi=200)
plt.close()
print(f"Saved plots to: {OUT_DIR}")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

# 1. โหลดข้อมูล (ปรับชื่อไฟล์ให้ตรงกับไฟล์ CSV ที่ดาวน์โหลดจาก Kaggle)
df = pd.read_csv("eeg_data.csv")

# ตรวจสอบข้อมูลเบื้องต้นและลบค่าว่าง (ถ้ามี)
df = df.dropna().copy()

# เลือกเฉพาะคอลัมน์ตัวเลขเป็น Features และแยกคอลัมน์ Label (ถ้ามี)
label_col = df.columns[-1]
y_true = df[label_col]
X = df.drop(columns=[label_col]).select_dtypes(include=[np.number])

# 2. ปรับมาตราส่วนข้อมูล
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. ค้นหาจำนวนกลุ่ม K ที่เหมาะสมด้วย Elbow Method และ Silhouette Score
inertias = []
sil_scores = []
k_range = range(2, 7)

for k in k_range:
  km = KMeans(n_clusters=k, random_state=42, n_init=10)
  labels = km.fit_predict(X_scaled)
  inertias.append(km.inertia_)
  sil_scores.append(silhouette_score(X_scaled, labels))

# กำหนดจำนวนกลุ่มที่ต้องการทดลอง (เช่น เท่ากับจำนวนคลาสหรือค่า K ที่เหมาะสม)
optimal_k = 3
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_scaled)

# 4. ประเมินผลการจัดกลุ่ม
sil = silhouette_score(X_scaled, clusters)
dbi = davies_bouldin_score(X_scaled, clusters)
ari = adjusted_rand_score(y_true, clusters)

print(f"Silhouette Score (K={optimal_k}): {sil:.4f}")
print(f"Davies-Bouldin Index (K={optimal_k}): {dbi:.4f}")
print(f"Adjusted Rand Index (เทียบกับ {label_col}): {ari:.4f}")

# 5. ลดมิติข้อมูลด้วย PCA เพื่อแสดงผลกราฟ 2 มิติ
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)

plt.figure(figsize=(8, 6))
scatter = plt.scatter(
    X_pca[:, 0], X_pca[:, 1], c=clusters, cmap="tab10", s=15, alpha=0.7
)
plt.title(f"EEG Clustering Results (K-Means, K={optimal_k})")
plt.xlabel("PC 1")
plt.ylabel("PC 2")
plt.colorbar(scatter, label="Cluster")
plt.tight_layout()
plt.show()
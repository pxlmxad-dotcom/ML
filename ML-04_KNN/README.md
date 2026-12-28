## ML-04 KNN: Classification of wine from chemistry
# Sommelier KNN — Wine Classification (ML-LAB-04)

โปรเจกต์จำแนกประเภทไวน์ด้วยอัลกอริทึม **k-Nearest Neighbor (KNN)** พร้อมการวิเคราะห์ผลของการปรับมาตราส่วนข้อมูล (Feature Scaling), การจูนค่า $k$ และ Distance Metric, รวมถึงการทดสอบตัดฟีเจอร์สี (Feature Stress Test / Ablation) เพื่อเชื่อมโยงกับบริบททางเคมีของไวน์

## Domain Background & Motivation

การจำแนกไวน์ด้วย KNN อาศัยความคล้ายคลึงของข้อมูลทางเคมี ซึ่งในทางปฏิบัติกลิ่นและรสชาติของไวน์เกิดจากสารเคมีนับร้อยชนิด ตั้งแต่ปัจจัยดินและธาตุอาหารในไร่องุ่น การหมัก (เช่น *esters*) การบ่ม ไปจนถึงกลิ่นเฉพาะตัว (เช่น *terpenes*) ที่เครื่องวิเคราะห์อย่าง GC-MS / GCxGC-TOFMS ใช้ตรวจจับได้ แนวคิดนี้ช่วยอธิบายทั้ง:

- **เหตุผลที่ต้องทำ Scaling:** สารเคมีแต่ละชนิดมีช่วงค่าและความเข้มข้นต่างกันมาก หากไม่ปรับสเกล ระยะทางใน KNN จะถูกครอบงำโดยฟีเจอร์ที่มีตัวเลขสูง

- **สาเหตุของความคลาดเคลื่อน (Error Analysis):** ไวน์บางสายพันธุ์มีโปรไฟล์กลิ่น/เคมีคาบเกี่ยวกัน (คล้าย Riesling กับ Sauvignon Blanc ที่มีโน้ตแอปเปิล ลูกแพร์ ซิตรัสเหมือนกัน) จึงอาจเกิดความสับสนในการจำแนก

*(อ้างอิงบริบท: บทความ "จากองุ่นสู่แก้วไวน์: เรื่องราวของเคมี รสชาติ และผู้คน" โดย LECO)*

## Workflow (Flowchart)
flowchart TD

    A[Load Wine Dataset / Custom CSV] --> B[Train/Test Split Stratified]

    B --> C[Feature Scaling: StandardScaler]

    C --> D[5-Fold CV Grid Search: k, metric, weights]

    D --> E[Select Best KNN Pipeline]

    E --> F[Evaluate on Test Set: Accuracy, Precision, Recall, F1]

    F --> G[Confusion Matrix & k-Tuning Curve]

    E --> H[Feature Stress Test: Drop Color Features]

    H --> I[Error Analysis & Discussion]
 
Key Results (จากชุดทดสอบ sommelier_knn.py)
---
| Experiment |  Accuracy  |  Macro F1  |  หมายเหตุ |
| :--- | :---: | :---: | :--- |
| Best KNN (All 13 features) | 0.9778 | 0.9771 | Weighted avg ~0.9795 (45 samples) |
| Without color (color_intensity, hue) | 0.9778 | 0.9771 | ยังแยกคลาสได้ดีแม้ไม่พึ่งสี |

ดูผลจูนค่า 

k
k และระยะทางทั้งหมดได้ที่ outputs/knn_cv_results.csv, outputs/k_tuning_curve.png และ outputs/confusion_matrix.png
Limitations & Future Work
ชุดข้อมูล load_wine มีขนาดเล็ก (178 ตัวอย่าง) และแยกคลาสค่อนข้างชัด จึงควรประเมินด้วย Repeated Cross-Validation และทดสอบกับข้อมูลไวน์ต่างปีเพาะปลูกหรือไวน์แบบ Blend เพิ่มเติม

โมเดล KNN ไวต่อสเกลข้อมูลและสัญญาณรบกวน (Noise) จึงต้องใช้ Pipeline ควบคู่กับ StandardScaler เพื่อป้องกัน Data Leakage
 

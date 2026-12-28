## ML-04 KNN: Classification of wine from chemistry

โปรเจกต์การจำแนกสายพันธุ์ไวน์ (Wine Classification) ด้วยอัลกอริทึม **k-Nearest Neighbors (KNN)** สำหรับปฏิบัติการ **ML-LAB-04** โดยไม่ได้มุ่งเน้นเพียงการจูนโมเดลให้ได้ค่าความแม่นยำสูงสุด แต่ยังออกแบบการทดลองเพื่อพิสูจน์ผลกระทบของ **Feature Scaling**, การเปรียบเทียบ **Distance Metric & Weights**, และการทำ **Feature Stress Test (Ablation)** เพื่อเชื่อมโยงกับบริบททางเคมีและกลิ่นรสของไวน์ในโลกความเป็นจริง

## Domain Background & Motivation

การจำแนกไวน์ด้วย KNN อาศัยความคล้ายคลึงของข้อมูลทางเคมี ซึ่งในทางปฏิบัติกลิ่นและรสชาติของไวน์เกิดจากสารเคมีนับร้อยชนิด ตั้งแต่ปัจจัยดินและธาตุอาหารในไร่องุ่น การหมัก (เช่น *esters*) การบ่ม ไปจนถึงกลิ่นเฉพาะตัว (เช่น *terpenes*) ที่เครื่องวิเคราะห์อย่าง GC-MS / GCxGC-TOFMS ใช้ตรวจจับได้ แนวคิดนี้ช่วยอธิบายทั้ง:

- **เหตุผลที่ต้องทำ Scaling:** สารเคมีแต่ละชนิดมีช่วงค่าและความเข้มข้นต่างกันมาก หากไม่ปรับสเกล ระยะทางใน KNN จะถูกครอบงำโดยฟีเจอร์ที่มีตัวเลขสูง

- **สาเหตุของความคลาดเคลื่อน (Error Analysis):** ไวน์บางสายพันธุ์มีโปรไฟล์กลิ่น/เคมีคาบเกี่ยวกัน (คล้าย Riesling กับ Sauvignon Blanc ที่มีโน้ตแอปเปิล ลูกแพร์ ซิตรัสเหมือนกัน) จึงอาจเกิดความสับสนในการจำแนก

*(อ้างอิงบริบท: บทความ "จากองุ่นสู่แก้วไวน์: เรื่องราวของเคมี รสชาติ และผู้คน" โดย LECO)*

 ## 📑 สารบัญ (Table of Contents)
- [1. บริบทและแรงบันดาลใจ (Domain Background)](#1-บริบทและแรงบันดาลใจ-domain-background)
- [2. ชุดข้อมูลและคุณสมบัติทางเคมี (Dataset Overview)](#2-ชุดข้อมูลและคุณสมบัติทางเคมี-dataset-overview)
- [3. ขั้นตอนการทำงาน (Workflow & Architecture)](#3-ขั้นตอนการทำงาน-workflow--architecture)
- [4. โครงสร้างโปรเจกต์ (Project Structure)](#4-โครงสร้างโปรเจกต์-project-structure)
- [5. วิธีการติดตั้งและใช้งาน (Installation & Usage)](#5-วิธีการติดตั้งและใช้งาน-installation--usage)
- [6. ผลการทดลองและวิเคราะห์ผล (Results & Discussion)](#6-ผลการทดลองและวิเคราะห์ผล-results--discussion)
- [7. ข้อจำกัดและแนวทางพัฒนาต่อ (Limitations & Future Work)](#7-ข้อจำกัดและแนวทางพัฒนาต่อ-limitations--future-work)
- [8. เอกสารอ้างอิง (References)](#8-เอกสารอ้างอิง-references)

## 1. บริบทและแรงบันดาลใจ (Domain Background)
เบื้องหลังกลิ่นและรสชาติของไวน์ที่ซับซ้อน (เช่น ซิตรัส ผลไม้เมืองร้อน ดอกไม้ หรือกลิ่นดิน) คือการทำงานร่วมกันของสารเคมีนับร้อยชนิด ตั้งแต่ปัจจัยด้านดิน ธาตุอาหาร (เช่น ไนโตรเจน กำมะถัน คาร์บอน) ความชื้นในไร่องุ่น กระบวนการหมักที่สร้างสารกลุ่ม *esters* ไปจนถึงกลิ่นเฉพาะตัวอย่าง *terpenes* และปฏิกิริยาระหว่างการบ่มในถังไม้ ซึ่งในห้องปฏิบัติการมีการใช้เครื่องมือวิเคราะห์ขั้นสูงอย่าง **GC-MS** และ **GCxGC-TOFMS** เพื่อแยกและตรวจวัดโปรไฟล์สารเคมีเหล่านี้
แนวคิดทางเคมีนี้ถูกนำมาใช้เป็นแกนหลักในการออกแบบโมเดล KNN 3 ประการ:
1. **เหตุผลที่ต้องทำ Feature Scaling:** สารเคมีแต่ละตัวในไวน์มีความเข้มข้นและสเกลตัวเลขต่างกันมาก (เช่น ค่า *proline* อยู่ในหลักร้อยถึงพัน ขณะที่ *nonflavanoid_phenols* อยู่ต่ำกว่า 1) หากไม่ใช้ `StandardScaler` ระยะทางแบบ Euclidean จะถูกครอบงำโดยฟีเจอร์ที่มีค่ามากเพียงไม่กี่ตัว
2. **การอธิบายความคลาดเคลื่อน (Error Analysis):** จากกรณีศึกษาการชิมไวน์ควบคู่โครมาโทแกรม พบว่าไวน์ต่างชนิดอาจมีโน้ตกลิ่นที่ทับซ้อนกันได้ (เช่น Riesling กับ Sauvignon Blanc ที่มีกลิ่นแอปเปิล ลูกแพร์ และซิตรัสคล้ายกัน) ซึ่งสะท้อนว่าในปริภูมิข้อมูลทางเคมี บางตัวอย่างอาจอยู่ใกล้ขอบเขตการตัดสินใจ (Decision Boundary) และทำให้ KNN ทายสลับคลาสกันได้
3. **Feature Stress Test (Ablation):** ทดสอบตัดฟีเจอร์ที่เกี่ยวกับสี (`color_intensity`, `hue`) ออก เพื่อจำลองสถานการณ์ที่ต้องจำแนกไวน์จากองค์ประกอบทางเคมีอื่นๆ โดยไม่พึ่งการมองเห็นด้วยตาเปล่า

## 2. ชุดข้อมูลและคุณสมบัติทางเคมี (Dataset Overview)
ใช้ชุดข้อมูล `load_wine` จาก `scikit-learn` (UCI Wine Dataset) ซึ่งเป็นผลการวิเคราะห์ทางเคมีของไวน์ 3 สายพันธุ์ (cultivars) ในภูมิภาคเดียวกันของอิตาลี:
| รายละเอียด | ข้อมูล |
| :--- | :--- |
| **จำนวนตัวอย่าง (Samples)** | 178 รายการ (แบ่ง Train 75% / Test 25% แบบ Stratified) |
| **จำนวนฟีเจอร์ (Features)** | 13 คุณสมบัติทางเคมี (ตัวเลขทั้งหมด) |
| **จำนวนคลาส (Classes)** | 3 คลาส (`class_0`, `class_1`, `class_2`) |
| **ตัวชี้วัดหลัก (Metrics)** | Accuracy, Macro F1-score, Precision, Recall, Confusion Matrix |
**กลุ่มฟีเจอร์ทั้ง 13 ตัว:**
- โครงสร้างและความเป็นกรด: `alcohol`, `malic_acid`, `ash`, `alcalinity_of_ash`, `magnesium`
- กลุ่มฟีนอลิกและรสฝาด: `total_phenols`, `flavanoids`, `nonflavanoid_phenols`, `proanthocyanins`, `od280/od315_of_diluted_wines`, `proline`
- กลุ่มสี (Visual/Color — ใช้ทดสอบ Ablation): `color_intensity`, `hue`

## 3. ขั้นตอนการทำงาน (Workflow & Architecture)
การประมวลผลทั้งหมดถูกห่อหุ้มไว้ใน `Pipeline` ของ `scikit-learn` เพื่อป้องกัน **Data Leakage** (ให้ `StandardScaler` เรียนรู้ค่าเฉลี่ยและส่วนเบี่ยงเบนมาตรฐานจากชุด Train หรือแต่ละ Fold เท่านั้น)

flowchart TD
   A[Load Wine Dataset / Custom CSV] --> B[Stratified Train/Test Split 75/25]
   B --> C[Compare Raw KNN vs Scaled KNN]
   B --> D[5-Fold Stratified CV Grid Search]
   subgraph Tuning["Hyperparameter Tuning (No Data Leakage)"]
       D --> E[Pipeline: StandardScaler + KNN]
       E --> F[Tune k, Distance Metric, Weights]
   end
   F --> G[Select Best Config by Macro F1]
   G --> H[Final Evaluation on Hold-out Test Set]
   H --> I[Save knn_cv_results.csv]
   H --> J[Save k_tuning_curve.png]
   H --> K[Save confusion_matrix.png]
   G --> L[Feature Stress Test: Drop Color Features]
   L --> M[Error Analysis & Domain Discussion]

## 4. โครงสร้างโปรเจกต์ (Project Structure)
ML-04/

├── sommelier_knn.py          # สคริปต์ทดลองหลัก (Wine Dataset + Tuning + Ablation)

├── sommelier_knn_csv.py      # สคริปต์เสริมสำหรับรันกับไฟล์ CSV ภายนอก

├── outputs/

│   ├── knn_cv_results.csv    # ตารางผล 5-Fold CV ของทุกค่า k, metric และ weights

│   ├── confusion_matrix.png  # ภาพเมทริกซ์ความสับสนบนชุด Test Set

│   └── k_tuning_curve.png    # กราฟเปรียบเทียบค่า Macro F1 ตามค่า k

└── README.md                 # เอกสารอธิบายโปรเจกต์และสรุปผลการทดลอง

## 5. วิธีการติดตั้งและใช้งาน (Installation & Usage)

ติดตั้งแพ็กเกจที่จำเป็น (แนะนำ Python 3.12 / 3.13)
Bash
pip install numpy pandas scikit-learn matplotlib
รันการทดลองหลัก (Wine Dataset)
Bash
python sommelier_knn.py
เมื่อรันเสร็จ สคริปต์จะแสดงผลลัพธ์ใน Terminal และสร้างไฟล์รายงานไว้ในโฟลเดอร์ outputs/ อัตโนมัติ
รันกับไฟล์ CSV จากภายนอก
Bash
python sommelier_knn_csv.py <path_to_csv> <target_column> # ตัวอย่าง:
python sommelier_knn_csv.py winequality-red.csv quality
 
## 6. ผลการทดลองและวิเคราะห์ผล (Results & Discussion)
6.1 สรุปผลการทดสอบบน Hold-out Test Set (45 ตัวอย่าง)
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

6.2 กราฟและภาพประกอบผลการทดลอง
#### กราฟการจูนค่า $k$ (Hyperparameter Tuning Curve)
![k Tuning Curve](outputs/k_tuning_curve.png)
#### เมทริกซ์ความสับสน (Confusion Matrix)
![Confusion Matrix](outputs/confusion_matrix.png)

## 7. ข้อจำกัดและแนวทางพัฒนาต่อ (Limitations & Future Work)
ขนาดชุดข้อมูล: load_wine มีจำนวนตัวอย่างค่อนข้างน้อย (178 ตัวอย่าง) และมีการแยกคลาสที่ชัดเจน การทดสอบเพียง Train/Test split เดียวอาจให้คะแนนชนกันได้ง่าย จึงควรใช้ Repeated Stratified K-Fold CV ร่วมด้วย
ความซับซ้อนของไวน์ในโลกจริง: ข้อมูลในแล็บนี้ยังไม่ครอบคลุมกรณีไวน์แบบผสม (Blend), กระบวนการผลิตเฉพาะทาง (เช่น saignée) หรือความแปรผันตามปีเพาะปลูก (Vintage) และอายุการบ่ม
การพัฒนาต่อ: สามารถนำโค้ด sommelier_knn_csv.py ไปทดสอบกับชุดข้อมูลขนาดใหญ่ขึ้น เช่น Wine Quality Dataset หรือข้อมูลโปรไฟล์สารระเหยจากเครื่องวิเคราะห์จริง เพื่อเปรียบเทียบ KNN กับโมเดลอื่น (เช่น Random Forest หรือ SVM)
## 8. เอกสารอ้างอิง (References)
LECO Thailand: จากองุ่นสู่แก้วไวน์: เรื่องราวของเคมี รสชาติ และผู้คน (Wine Flavour & GCxGC-TOFMS)
scikit-learn Documentation: KNeighborsClassifier, StandardScaler, Pipeline, และ load_wine dataset

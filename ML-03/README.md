# 🍷 Multi-class Classification with Decision Tree (Wine Dataset)
![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikit-learn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-11557c)
![Status](https://img.shields.io/badge/Status-Completed-success)

โปรเจกต์นี้แสดงการสร้างแบบจำลอง **Decision Tree Classifier** สำหรับจำแนกประเภทข้อมูลหลายกลุ่ม (Multi-class Classification) โดยใช้ชุดข้อมูล **Wine Dataset** เพื่อศึกษาความสัมพันธ์ระหว่างความลึกของต้นไม้ (`max_depth`) กับปัญหา **Underfitting** และ **Overfitting**
---
## 📁 โครงสร้างโปรเจกต์
ML03-Wine-DecisionTree/

├── src/

│   └── train_dt.py          # สคริปต์ฝึกโมเดล เทียบ max_depth และสร้างกราฟ

├── outputs/

│   ├── depth_comparison.png # กราฟเปรียบเทียบ Train vs Test Accuracy

│   ├── confusion_matrix.png # ตาราง Confusion Matrix ของโมเดลที่ดีที่สุด

│   └── tree_plot.png          # แผนภาพต้นไม้ตัดสินใจ

└── README.md                # เอกสารอธิบายโปรเจกต์และสรุปผลการทดลอง

## 🛠️ เทคโนโลยีที่ใช้

| เครื่องมือ / ไลบรารี | หน้าที่หลัก |
| :--- | :--- |
| **Python** | ภาษาหลักสำหรับพัฒนาสคริปต์ |
| **NumPy** | จัดการข้อมูลเชิงตัวเลขและอาร์เรย์ |
| **scikit-learn** | โหลดชุดข้อมูล แบ่ง Train/Test เทรน Decision Tree และวัดผล |
| **Matplotlib** | สร้างกราฟเปรียบเทียบ Confusion Matrix และแผนภาพต้นไม้ |
| **VS Code / Google Colab** | สภาพแวดล้อมสำหรับเขียนและรันโค้ด |
| **Git & GitHub** | จัดเก็บซอร์สโค้ดและเผยแพร่โปรเจกต์ |

## 📊 ผลการทดลอง
### 1. เปรียบเทียบค่า `max_depth`
| `max_depth` | Train Accuracy | Test Accuracy | หมายเหตุ |
| :---: | :---: | :---: | :--- |
| `1` | 0.6620 | 0.5833 | Underfitting |
| `2` | 0.9366 | 0.8611 | - |
| `3` | 0.9930 | 0.9444 | - |
| `4` | 1.0000 | 0.9444 | - |
| `5` | 1.0000 | 0.9444 | - |
| `None` | (กรอกค่าจริง) | (กรอกค่าจริง) | เสี่ยง Overfitting |
### 2. Confusion Matrix และแผนภาพต้นไม้ตัดสินใจ
| Confusion Matrix | Decision Tree Visualization |
| :---: | :---: |
| ![Confusion Matrix](outputs/confusion_matrix.png) | ![Decision Tree](outputs/tree_plot.png) |

## สรุป
- Decision Tree อ่านง่ายและไม่จำเป็นต้องปรับมาตราส่วนข้อมูลก่อนเทรน
- `max_depth=None` เสี่ยงเกิด Overfitting
- การเทียบ Accuracy ร่วมกับ Confusion Matrix และ `plot_tree` ช่วยเลือกความลึกได้เหมาะขึ้น


# BÁO CÁO KỸ THUẬT TUẦN 8: GIẢI THÍCH MÔ HÌNH ĐA MỐC (EXPLAINABLE AI), KHUNG ADAPTED SEDL VÀ ỨNG DỤNG DEMO

**Giai đoạn:** Tuần 8 (Gộp Tuần 9 & Tuần 10 theo kế hoạch rút gọn)  
**Ngày hoàn thành & Chuẩn hóa:** 27/11/2026  
**Tác giả thực hiện:** Vũ Hoà Bình (MSSV: `202416137`)  
**Notebooks & Ứng dụng tự chủ:** [`07_model_explanation.ipynb`](file:///c:/Users/mrore/Project_I/notebooks/07_model_explanation.ipynb) | [`demo/app.py`](file:///c:/Users/mrore/Project_I/demo/app.py) | [`README.md`](file:///c:/Users/mrore/Project_I/README.md) | [`requirements.txt`](file:///c:/Users/mrore/Project_I/requirements.txt)  
**Artifacts đầu ra:** [`week8_xai_metrics.json`](file:///c:/Users/mrore/Project_I/data/processed/week8_xai/week8_xai_metrics.json) | [`top_features_grouped_consensus_4milestones_week8.csv`](file:///c:/Users/mrore/Project_I/data/processed/week8_xai/top_features_grouped_consensus_4milestones_week8.csv) | [`top_features_consensus_4milestones_week8.csv`](file:///c:/Users/mrore/Project_I/data/processed/week8_xai/top_features_consensus_4milestones_week8.csv) | [`case_studies_week8.json`](file:///c:/Users/mrore/Project_I/data/processed/week8_xai/case_studies_week8.json) | [`demo_oof_all_milestones_summary.csv`](file:///c:/Users/mrore/Project_I/data/processed/week8_xai/demo_oof_all_milestones_summary.csv)

---

## 1. Tóm tắt Điều hành (Executive Summary)

Tuần 8 hoàn thiện bước chuyển hóa từ mô hình dự báo đã hiệu chuẩn sang **hệ thống hỗ trợ ra quyết định sư phạm minh bạch và có thể vận hành thực tế** trên **toàn bộ 4 lát cắt tiến độ học tập (`25%, 50%, 75%, 100% dynamic_active`)**. Trên nền tảng mô hình **`XGBoost (Tuned)` đã hiệu chuẩn xác suất (`scale_pos_weight = 1.0`)** (gói 5-Fold 4 mốc [`models/best_model_5fold_4milestones.joblib`](file:///c:/Users/mrore/Project_I/models/best_model_5fold_4milestones.joblib), đồng bộ chuẩn hóa `OULAD5FoldCVEngine` với `05`, `06` và tương thích ngược với [`models/best_model.pkl`](file:///c:/Users/mrore/Project_I/models/best_model.pkl)) với $114$ cột đặc trưng mã hóa từ $94$ biến gốc, đề tài đã triển khai đồng bộ **3 kỹ thuật Explainable AI (XAI)** khử thổi phồng One-Hot Encoding (OHE), trích xuất **Ngưỡng Rủi ro Định lượng ($\phi = 0$ & $\tau^*_k$)** và **Ứng dụng Demo Streamlit 3 Tab** (tích hợp tra cứu Hồ sơ Sinh viên theo ID):

1. **Tái lập chính xác 5-Fold Out-of-Fold & Exact TreeSHAP qua cả 4 mốc (`max error <= 3.91e-07`):** Toàn bộ $96{,}530$ lượt dự đoán OOF qua 4 mốc (`25%`: $N=26{,}248$; `50%`: $N=24{,}601$; `75%`: $N=23{,}159$; `100%`: $N=22{,}522$) được giải thích chuẩn xác trên từng Fold kiểm thử độc lập (**Zero Data Leakage**) bằng **Exact TreeSHAP** (`pred_contribs=True`) `[Lundberg et al., 2020]`. Hiệu năng `ROC-AUC` tăng đều `0.8485 → 0.9071 → 0.9460 → 0.9656`, `Recall` đạt `0.7750 → 0.7894 → 0.7914 → 0.8338`, `F1` đạt `0.7244 → 0.7796 → 0.8263 → 0.8646`, `Brier Score` giảm từ `0.1510 → 0.1111 → 0.0782 → 0.0586`, với sai số cộng tính Shapley tối đa đều $\le 3.91 \times 10^{-7}$.
2. **Đồng thuận Toàn cục Khử Thổi phồng OHE (`Parent-Grouped`) & Tiến hóa Top 10 (`25% -> 100%`):** Khi gộp các cột giả One-Hot Encoding về $94$ biến gốc trước khi lấy trị tuyệt đối (`Parent-Grouped Exact TreeSHAP` và `Joint OHE Permutation`), độ nhất quán xếp hạng cải thiện rõ so với mức $114$ cột thô ($\rho(\text{SHAP, Perm}) = 0.8108, 0.8065, 0.7653, 0.8634$ so với $0.7601, 0.7359, 0.6865, 0.8448$), đồng thời loại bỏ hệ số thổi phồng **`1.569x–1.661x`** ở `region` ($13$ cột OHE) và **`1.393x–1.593x`** ở `code_module` ($7$ cột OHE). Trục dẫn dắt dịch chuyển từ điểm số sớm tại `25%` (`weighted_avg_score` `13.88%`, `avg_score` `13.00%`) sang tỷ lệ nộp bài tại `50%` (`submission_rate` `20.20%`), vắng mặt kết hợp điểm tích lũy tại `75%` (`days_since_last_activity` `18.62%`, `weighted_avg_score` `17.41%`, `submission_rate` `12.44%`), và chuỗi ngưng tương tác dài nhất tại `100%` (`max_inactivity_streak` `16.58%`).
3. **Phân phối Beeswarm 4 Mốc & Dịch chuyển Khung Adapted 3D-SEDL + Context (`25% -> 100%`):** Khi ánh xạ $94$ biến gốc về khung **Adapted 3D-SEDL + Demographic & Context** `[Bergdahl et al., 2024]` (`42 Behavioural`, `29 Cognitive`, `8 Social`, `15 Demographic & Context`; không gán nhãn giả chiều `Emotional` vì OULAD thiếu biến cảm xúc trực tiếp), tỷ trọng nhóm **`Demographic & Context`** (OHE-grouped) giảm hơn **3 lần** từ **`18.10%`** (`25%`) xuống **`10.25%`** (`50%`), **`7.24%`** (`75%`) và **`5.45%`** (`100%`), nhường chỗ cho **`Behavioural`** vọt từ **`42.06%`** lên **`62.79%`**, trong khi **`Cognitive`** giữ vai trò trụ cột **`38.75% → 30.65%`** (dẫn đầu về cường độ trên mỗi biến tại `25%` là `0.0404/biến`), còn **`Social`** đóng góp **`1.09% → 1.70% → 1.11%`**.
4. **Ngưỡng Rủi ro Định lượng ($\phi = 0$ & $\tau^*_k$) & Giải thích Cục bộ (16 Case Studies + Quỹ đạo Cá nhân):** Trích xuất ngưỡng đảo dấu Exact TreeSHAP ($\phi = 0$) trên toàn bộ không gian OOF cho 5 biến chủ chốt (`weighted_avg_score` `62.90–69.11` điểm, `submission_rate` `0.80–0.90`, `days_since_last_activity` `7.28 → 38.99` ngày, `consistency_score` `0.78–0.82`, `max_inactivity_streak` `16.18 → 57.04` ngày) kết hợp ngưỡng phân loại $\bar{\tau}^*_k$ (`0.344; 0.354; 0.428; 0.402`) và 4 phân tầng rủi ro. Trên 16 Case Studies (`TP/FP/TN/FN` $\times$ 4 mốc) và quỹ đạo dọc thời gian của SV `#604918` (`FFF-2013J`), hệ thống sử dụng **Exact TreeSHAP Waterfall** để phân tích nguyên nhân dự báo trên từng cá nhân qua 4 giai đoạn học tập. Notebook [`07_model_explanation.ipynb`](file:///c:/Users/mrore/Project_I/notebooks/07_model_explanation.ipynb) vượt qua toàn bộ **11/11 Unit Tests**.

---

## 2. Tái lập Thực nghiệm OOF 5-Fold & Cơ chế Exact TreeSHAP qua 4 Mốc

### 2.1. Kiểm chứng Hiệu năng 5-Fold Out-of-Fold (`25%, 50%, 75%, 100% dynamic_active`)

Notebook [`07_model_explanation.ipynb`](file:///c:/Users/mrore/Project_I/notebooks/07_model_explanation.ipynb) nạp và kiểm chứng đồng bộ 5 mô hình đã hiệu chuẩn (`scale_pos_weight = 1.0`), 5 bộ tiền xử lý chuẩn hóa `OULAD5FoldCVEngine` và 5 ngưỡng tối ưu nội bộ $\tau^*_k$ (tìm bằng tối đa hóa $F_1$ với ràng buộc $\text{Recall} \ge 0.75$ trên OOF trong Train) cho cả 4 mốc trong [`models/best_model_5fold_4milestones.joblib`](file:///c:/Users/mrore/Project_I/models/best_model_5fold_4milestones.joblib) để bảo đảm **0% Data Leakage** `[Kaufman et al., 2012]`.

| Mốc (`dynamic_active`) | Số mẫu ($N$) | Tỷ lệ At-Risk | $\bar{\tau}^*_k$ | ROC-AUC | PR-AUC | Recall | Precision | F1-Score | Accuracy | Brier Score | Max SHAP Err | Ma trận Nhầm lẫn OOF (`TN / FP / FN / TP`) |
|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **25%** | 26,248 | 41.39% | 0.344 | 0.8485 | 0.8288 | 0.7750 | 0.6803 | 0.7244 | 0.7560 | 0.1510 | `3.68e-07` | `11,424 / 3,961 / 2,444 / 8,419` |
| **50%** | 24,601 | 37.46% | 0.354 | 0.9071 | 0.8861 | 0.7894 | 0.7704 | 0.7796 | 0.8328 | 0.1111 | `3.16e-07` | `13,212 / 2,173 / 1,941 / 7,275` |
| **75%** | 23,159 | 33.57% | 0.428 | 0.9460 | 0.9249 | 0.7914 | 0.8666 | 0.8263 | 0.8884 | 0.0782 | `3.08e-07` | `14,422 / 963 / 1,622 / 6,152` |
| **100%** | 22,522 | 31.69% | 0.402 | **0.9656** | **0.9487** | **0.8338** | **0.8992** | **0.8646** | **0.9173** | **0.0586** | `3.91e-07` | `14,709 / 676 / 1,186 / 5,951` |

Chi tiết từng phân vùng (Fold 1--5) theo từng mốc:
- **Mốc 25%:** Fold 1 ($\tau^*_1=0.35$, AUC `0.8494`, Rec `0.7576`, F1 `0.7225`, Err `2.72e-07`), Fold 2 ($\tau^*_2=0.33$, AUC `0.8422`, Rec `0.7822`, F1 `0.7170`, Err `3.00e-07`), Fold 3 ($\tau^*_3=0.36$, AUC `0.8481`, Rec `0.7601`, F1 `0.7191`, Err `2.17e-07`), Fold 4 ($\tau^*_4=0.33$, AUC `0.8543`, Rec `0.7960`, F1 `0.7315`, Err `2.75e-07`), Fold 5 ($\tau^*_5=0.35$, AUC `0.8486`, Rec `0.7791`, F1 `0.7319`, Err `3.68e-07`).
- **Mốc 50%:** Fold 1 ($\tau^*_1=0.36$, AUC `0.9026`, Rec `0.7851`, F1 `0.7746`, Err `2.44e-07`), Fold 2 ($\tau^*_2=0.33$, AUC `0.9089`, Rec `0.8010`, F1 `0.7798`, Err `2.78e-07`), Fold 3 ($\tau^*_3=0.35$, AUC `0.9066`, Rec `0.7922`, F1 `0.7745`, Err `3.16e-07`), Fold 4 ($\tau^*_4=0.38$, AUC `0.9084`, Rec `0.7759`, F1 `0.7874`, Err `2.95e-07`), Fold 5 ($\tau^*_5=0.35$, AUC `0.9087`, Rec `0.7927`, F1 `0.7817`, Err `2.99e-07`).
- **Mốc 75%:** Fold 1 ($\tau^*_1=0.49$, AUC `0.9441`, Rec `0.7659`, F1 `0.8303`, Err `3.08e-07`), Fold 2 ($\tau^*_2=0.38$, AUC `0.9462`, Rec `0.8024`, F1 `0.8177`, Err `2.46e-07`), Fold 3 ($\tau^*_3=0.51$, AUC `0.9453`, Rec `0.7621`, F1 `0.8232`, Err `2.84e-07`), Fold 4 ($\tau^*_4=0.42$, AUC `0.9454`, Rec `0.7897`, F1 `0.8250`, Err `3.06e-07`), Fold 5 ($\tau^*_5=0.34$, AUC `0.9490`, Rec `0.8367`, F1 `0.8356`, Err `2.87e-07`).
- **Mốc 100%:** Fold 1 ($\tau^*_1=0.38$, AUC `0.9669`, Rec `0.8451`, F1 `0.8670`, Err `3.10e-07`), Fold 2 ($\tau^*_2=0.42$, AUC `0.9655`, Rec `0.8074`, F1 `0.8588`, Err `2.47e-07`), Fold 3 ($\tau^*_3=0.36$, AUC `0.9666`, Rec `0.8620`, F1 `0.8703`, Err `3.00e-07`), Fold 4 ($\tau^*_4=0.49$, AUC `0.9649`, Rec `0.7968`, F1 `0.8588`, Err `2.86e-07`), Fold 5 ($\tau^*_5=0.36$, AUC `0.9643`, Rec `0.8577`, F1 `0.8681`, Err `3.91e-07`).

### 2.2. Bảo đảm Tính chính xác Toán học của Exact TreeSHAP

Giá trị Shapley $\phi_i(x)$ được tính trong không gian log-odds bằng động cơ TreeSHAP tích hợp trong nhân C++ của XGBoost (`pred_contribs=True`), thỏa mãn tiên đề cộng tính địa phương `[Lundberg & Lee, 2017; Lundberg et al., 2020]`: $f(x) = \phi_0 + \sum_{i=1}^{114} \phi_i(x)$ và $\widehat{P}(\text{At-Risk}\mid x) = \sigma(f(x))$. Sai số tái lập tối đa qua toàn bộ 20 phân vùng kiểm thử ($96{,}530$ lượt OOF trên cả 4 mốc) đều $\le 3.91 \times 10^{-7}$.

---

## 3. Giải thích Toàn cục (Global XAI) Khử Thổi phồng OHE & Tiến hóa Top 10 qua 4 Mốc

### 3.1. Kiểm toán Thổi phồng One-Hot Encoding (OHE) & Độ nhất quán Xếp hạng Spearman

Khi cộng gộp ngây thơ $\sum_{k \in \text{OHE}(g)} \mathbb{E}[|\phi_k|]$ đối với các biến phân loại mã hóa One-Hot (`region` 13 cột, `code_module` 7 cột), các phần bù trái dấu giữa các cột bị cộng dồn trị tuyệt đối gây thổi phồng tầm quan trọng. Áp dụng nguyên lý cộng tính đại số của Shapley theo từng cá nhân trước khi lấy trị tuyệt đối ($\phi_g(x) = \sum_{k \in \text{OHE}(g)} \phi_k(x)$) và **Joint OHE Permutation** (hoán vị đồng thời khối cột $\text{OHE}(g)$ trên Test Fold $k$) `[Breiman, 2001; Chen & Guestrin, 2016]`:
- **Hệ số thổi phồng (`naive_sum / grouped_abs`):** `region` bị thổi phồng **`1.569x` (25%)**, **`1.639x` (50%)**, **`1.661x` (75%)**, **`1.647x` (100%)**; `code_module` bị thổi phồng **`1.416x` (25%)**, **`1.393x` (50%)**, **`1.593x` (75%)**, **`1.493x` (100%)**; `gender` (`1.063x–1.069x`) và `disability` (`1.015x–1.045x`).
- **Tương quan Thứ hạng Spearman $\rho$ `[Spearman, 1904]` (Parent-Grouped 94 biến vs. Raw 114 cột):**

| Mốc | Số mẫu OOF | Grouped $\rho(\text{SHAP, Perm})$ | Grouped $\rho(\text{SHAP, Gain})$ | Grouped $\rho(\text{Perm, Gain})$ | Raw 114 $\rho(\text{S, P})$ / $\rho(\text{S, G})$ / $\rho(\text{P, G})$ | Tổng Đồng thuận Top 10 (Grouped) |
|:---:|---:|---:|---:|---:|---|---:|
| **25%** | 26,248 | 0.8108 | **0.8344** | 0.6631 | `0.7601 / 0.7897 / 0.6420` | 62.81% |
| **50%** | 24,601 | 0.8065 | 0.8191 | 0.7320 | `0.7359 / 0.8249 / 0.6821` | 69.19% |
| **75%** | 23,159 | 0.7653 | 0.7301 | 0.7023 | `0.6865 / 0.7082 / 0.6641` | 76.05% |
| **100%** | 22,522 | **0.8634** | 0.8014 | **0.7955** | `0.8448 / 0.8095 / 0.7985` | **77.57%** |

Công thức tổng hợp: $\text{Consensus Score (\%)} = 0.45 \times \text{Grouped SHAP}_{\text{share}} + 0.35 \times \text{Joint Perm}_{\text{share}} + 0.20 \times \text{Gain}_{\text{share}}$.

### 3.2. Bảng Top 10 Đặc trưng Đồng thuận (Parent-Grouped) qua Cả 4 Mốc Thời gian

| Mốc | Hạng | Biến gốc (`parent_feature`) | Chiều Adapted SEDL | Đồng thuận (%) | Grouped TreeSHAP $|\phi_g|$ (% / #) | Joint Perm $\Delta$AUC (% / #) | XGBoost Gain (% / #) |
|:---:|:---:|---|---|---:|---:|---:|---:|
| **25%** | 1 | `weighted_avg_score` | Cognitive | **13.88%** | 0.3415 (`11.29%`, #1) | 0.0162 (`17.79%`, #2) | 192.02 (`12.87%`, #1) |
| **25%** | 2 | `avg_score` | Cognitive | **13.00%** | 0.3090 (`10.22%`, #2) | 0.0179 (`19.63%`, #1) | 114.67 (`7.69%`, #3) |
| **25%** | 3 | `course_progress_submission_rate` | Behavioural | **6.09%** | 0.1461 (`4.83%`, #5) | 0.0087 (`9.56%`, #3) | 42.36 (`2.84%`, #7) |
| **25%** | 4 | `submission_rate` | Behavioural | **5.44%** | 0.1607 (`5.31%`, #4) | 0.0053 (`5.85%`, #6) | 74.98 (`5.03%`, #4) |
| **25%** | 5 | `highest_education` | Demog. & Context | **4.87%** | 0.1635 (`5.40%`, #3) | 0.0057 (`6.25%`, #5) | 18.96 (`1.27%`, #17) |
| **25%** | 6 | `code_module` (7 OHE) | Demog. & Context | **4.82%** | 0.1244 (`4.11%`, #9) | 0.0070 (`7.70%`, #4) | 20.35 (`1.36%`, #15) |
| **25%** | 7 | `avg_days_before_deadline` | Behavioural | **3.92%** | 0.1314 (`4.34%`, #8) | 0.0042 (`4.63%`, #7) | 25.46 (`1.71%`, #12) |
| **25%** | 8 | `days_since_last_activity` | Behavioural | **3.92%** | 0.1434 (`4.74%`, #6) | 0.0034 (`3.77%`, #9) | 34.58 (`2.32%`, #8) |
| **25%** | 9 | `consistency_score` | Behavioural | **3.64%** | 0.1329 (`4.39%`, #7) | 0.0035 (`3.81%`, #8) | 24.64 (`1.65%`, #13) |
| **25%** | 10 | `active_weeks` | Behavioural | **3.23%** | 0.0921 (`3.04%`, #11) | 0.0004 (`0.43%`, #23) | 127.26 (`8.53%`, #2) |
| **50%** | 1 | `submission_rate` | Behavioural | **20.20%** | 0.6075 (`16.31%`, #1) | 0.0188 (`22.27%`, #2) | 382.56 (`25.34%`, #1) |
| **50%** | 2 | `weighted_avg_score` | Cognitive | **14.99%** | 0.3777 (`10.14%`, #2) | 0.0227 (`26.87%`, #1) | 76.97 (`5.10%`, #4) |
| **50%** | 3 | `days_since_last_activity` | Behavioural | **8.62%** | 0.3426 (`9.19%`, #3) | 0.0074 (`8.74%`, #4) | 107.16 (`7.10%`, #2) |
| **50%** | 4 | `earned_weight_score` | Cognitive | **7.05%** | 0.2565 (`6.88%`, #4) | 0.0088 (`10.44%`, #3) | 22.10 (`1.46%`, #9) |
| **50%** | 5 | `clicks_last_2_weeks` | Behavioural | **5.08%** | 0.2115 (`5.68%`, #5) | 0.0027 (`3.25%`, #6) | 104.56 (`6.93%`, #3) |
| **50%** | 6 | `avg_score` | Cognitive | **4.24%** | 0.1799 (`4.83%`, #6) | 0.0034 (`3.97%`, #5) | 50.80 (`3.37%`, #6) |
| **50%** | 7 | `clicks_trend` | Behavioural | **2.53%** | 0.1146 (`3.08%`, #7) | 0.0024 (`2.88%`, #7) | 10.42 (`0.69%`, #29) |
| **50%** | 8 | `course_progress_submission_rate` | Behavioural | **2.23%** | 0.0854 (`2.29%`, #12) | 0.0010 (`1.14%`, #16) | 60.24 (`3.99%`, #5) |
| **50%** | 9 | `highest_education` | Demog. & Context | **2.18%** | 0.1128 (`3.03%`, #8) | 0.0015 (`1.77%`, #10) | 14.74 (`0.98%`, #16) |
| **50%** | 10 | `code_module` (7 OHE) | Demog. & Context | **2.09%** | 0.0750 (`2.01%`, #14) | 0.0023 (`2.72%`, #8) | 17.93 (`1.19%`, #12) |
| **75%** | 1 | `days_since_last_activity` | Behavioural | **18.62%** | 0.7085 (`16.37%`, #1) | 0.0145 (`20.16%`, #2) | 319.59 (`21.01%`, #1) |
| **75%** | 2 | `weighted_avg_score` | Cognitive | **17.41%** | 0.4644 (`10.73%`, #3) | 0.0238 (`33.00%`, #1) | 78.61 (`5.17%`, #3) |
| **75%** | 3 | `submission_rate` | Behavioural | **12.44%** | 0.5272 (`12.18%`, #2) | 0.0075 (`10.38%`, #4) | 252.88 (`16.62%`, #2) |
| **75%** | 4 | `earned_weight_score` | Cognitive | **9.35%** | 0.4123 (`9.53%`, #4) | 0.0096 (`13.35%`, #3) | 29.77 (`1.96%`, #9) |
| **75%** | 5 | `course_progress_submission_rate` | Behavioural | **4.60%** | 0.2259 (`5.22%`, #5) | 0.0029 (`4.08%`, #5) | 62.75 (`4.12%`, #4) |
| **75%** | 6 | `avg_score` | Cognitive | **3.17%** | 0.1655 (`3.82%`, #7) | 0.0019 (`2.63%`, #6) | 40.07 (`2.63%`, #8) |
| **75%** | 7 | `max_inactivity_streak` | Behavioural | **3.10%** | 0.1882 (`4.35%`, #6) | 0.0013 (`1.76%`, #9) | 40.13 (`2.64%`, #7) |
| **75%** | 8 | `clicks_last_2_weeks` | Behavioural | **2.98%** | 0.1585 (`3.66%`, #8) | 0.0014 (`1.97%`, #8) | 48.91 (`3.21%`, #6) |
| **75%** | 9 | `clicks_trend` | Behavioural | **2.38%** | 0.1391 (`3.21%`, #9) | 0.0016 (`2.28%`, #7) | 10.04 (`0.66%`, #18) |
| **75%** | 10 | `active_span_days` | Behavioural | **1.99%** | 0.1055 (`2.44%`, #11) | 0.0002 (`0.22%`, #23) | 62.55 (`4.11%`, #5) |
| **100%** | 1 | `max_inactivity_streak` | Behavioural | **16.58%** | 0.7476 (`15.15%`, #1) | 0.0088 (`14.28%`, #3) | 371.77 (`23.85%`, #1) |
| **100%** | 2 | `submission_rate` | Behavioural | **13.00%** | 0.5614 (`11.37%`, #3) | 0.0120 (`19.45%`, #1) | 83.58 (`5.36%`, #4) |
| **100%** | 3 | `days_since_last_activity` | Behavioural | **12.61%** | 0.6249 (`12.66%`, #2) | 0.0093 (`15.14%`, #2) | 125.77 (`8.07%`, #3) |
| **100%** | 4 | `weighted_avg_score` | Cognitive | **9.10%** | 0.3703 (`7.50%`, #5) | 0.0086 (`13.94%`, #4) | 65.36 (`4.19%`, #5) |
| **100%** | 5 | `avg_score` | Cognitive | **7.46%** | 0.3486 (`7.06%`, #6) | 0.0064 (`10.45%`, #5) | 48.83 (`3.13%`, #6) |
| **100%** | 6 | `earned_weight_score` | Cognitive | **7.26%** | 0.4096 (`8.30%`, #4) | 0.0054 (`8.82%`, #6) | 34.41 (`2.21%`, #7) |
| **100%** | 7 | `course_progress_submission_rate` | Behavioural | **5.15%** | 0.1902 (`3.85%`, #7) | 0.0008 (`1.32%`, #10) | 229.92 (`14.75%`, #2) |
| **100%** | 8 | `clicks_trend` | Behavioural | **3.09%** | 0.1842 (`3.73%`, #8) | 0.0022 (`3.64%`, #7) | 10.92 (`0.70%`, #18) |
| **100%** | 9 | `active_span_days` | Behavioural | **1.86%** | 0.1203 (`2.44%`, #9) | 0.0007 (`1.08%`, #11) | 29.99 (`1.92%`, #8) |
| **100%** | 10 | `total_course_assessments` | Demog. & Context | **1.47%** | 0.0668 (`1.35%`, #13) | 0.0011 (`1.77%`, #8) | 18.56 (`1.19%`, #12) |

![Hình 38: Đối sánh 3 Kỹ thuật Giải thích Toàn cục (Grouped Exact TreeSHAP, Joint OHE Permutation, Gain) qua 4 Mốc](figures/38_week8_global_xai_3methods_4milestones.png)

![Hình 39: Tiến hóa Top 10 Đặc trưng Đồng thuận theo 4 Chiều Adapted SEDL qua 4 Mốc](figures/39_week8_top10_sedl_consensus_4milestones.png)

> **Phát hiện phương pháp luận (Collinearity giữa Gain, Permutation và SHAP):** Tại mốc `25%`, `active_weeks` xếp #2 theo Gain (`8.53%`) nhưng tụt xuống #23 theo Joint Permutation (`0.43%`) và #11 theo Grouped SHAP (`3.04%`); tương tự tại `100%`, `course_progress_submission_rate` đứng #2 theo Gain (`14.75%`) nhưng chỉ đứng #7 theo SHAP (`3.85%`) và #10 theo Permutation (`1.32%`). Kết hợp 3 phương pháp khử thổi phồng OHE loại bỏ thiên lệch chọn nhánh gốc và phân bổ công bằng đóng góp giữa các biến tương quan.

---

## 4. Phân phối SHAP Beeswarm & Tiến hóa Khung Adapted 3D-SEDL + Context (`25% -> 100%`)

Toàn bộ $94$ biến gốc ($114$ cột OHE) được ánh xạ theo khung **Adapted 3D-SEDL + Demographic & Context** `[Bergdahl et al., 2024]`: **`42` Behavioural**, **`29` Cognitive**, **`8` Social**, và **`15` Demographic & Context** ($35$ cột OHE). Khung giữ nguyên phân tách rõ `Demographic & Context` khỏi 3 chiều gắn kết học tập quan sát được trên LMS (không gán nhãn `Emotional` vì OULAD không thu thập nhật ký cảm xúc tự báo cáo). Hình 40 trình bày 4 biểu đồ **Exact TreeSHAP Beeswarm** (Top 12 đặc trưng) và Hình 41 tổng hợp tỷ trọng OHE-Grouped lẫn cường độ trung bình trên mỗi biến gốc:

| Mốc (`dynamic_active`) | Số mẫu ($N$) | ROC-AUC 5-Fold | Tổng Grouped $|\phi_g|$ | Behavioural (% / TB biến) | Cognitive (% / TB biến) | Social (% / TB biến) | Demog. & Context (% / TB biến) | Top 2 Biến Grouped SHAP |
|:---:|---:|---:|---:|---:|---:|---:|---:|---|
| **25%** | 26,248 | 0.8485 | 3.0248 | **42.06%** (`0.0303`) | **38.75%** (`0.0404`) | **1.09%** (`0.0041`) | **18.10%** (`0.0365`) | `weighted_avg_score` (`0.3415`), `avg_score` (`0.3090`) |
| **50%** | 24,601 | 0.9071 | 3.7257 | **54.54%** (`0.0484`) | **33.85%** (`0.0435`) | **1.37%** (`0.0064`) | **10.25%** (`0.0255`) | `submission_rate` (`0.6075`), `weighted_avg_score` (`0.3777`) |
| **75%** | 23,159 | 0.9460 | 4.3286 | **58.26%** (`0.0600`) | **32.80%** (`0.0490`) | **1.70%** (`0.0092`) | **7.24%** (`0.0209`) | `days_since_last_activity` (`0.7085`), `submission_rate` (`0.5272`) |
| **100%** | 22,522 | 0.9656 | 4.9359 | **62.79%** (`0.0738`) | **30.65%** (`0.0522`) | **1.11%** (`0.0069`) | **5.45%** (`0.0179`) | `max_inactivity_streak` (`0.7476`), `days_since_last_activity` (`0.6249`) |

*(Ghi chú kiểm chứng: Nếu tính thô trên $114$ cột OHE chưa gộp, tổng $\sum |\phi_k|$ là `3.0892 → 4.9543` với `Demographic & Context` bị thổi phồng thành `19.81% → 5.80%`, `Behavioural` `41.18% → 62.56%`.)*

![Hình 40: Phân phối Exact TreeSHAP Beeswarm (Top 12 Đặc trưng) qua 4 Mốc](figures/40_week8_shap_beeswarm_4milestones.png)

![Hình 41: Tiến hóa Adapted 3D-SEDL + Context (Khử Thổi phồng OHE) & Cường độ Mỗi Biến qua 4 Mốc](figures/41_week8_sedl_4d_evolution_4milestones.png)

- **Giai đoạn khởi đầu (`25%`, Hình 40A & 41B):** `Demographic & Context` chiếm `18.10%` (`0.5475`), nhưng tính theo **cường độ trên mỗi biến gốc**, **`Cognitive` (`0.0404/biến`)** mới là nhóm dẫn đầu, theo sát là `Demographic & Context` (`0.0365/biến`) và `Behavioural` (`0.0303/biến`).
- **Giai đoạn giữa đến cuối khóa (`50% -> 100%`, Hình 40B–D & 41):** `Behavioural` tăng vọt từ **`42.06%`** lên **`62.79%`** (cường độ `0.0303 → 0.0738/biến`, tăng $2.44\times$), đưa tổng tín hiệu SHAP từ `3.0248` lên `4.9359` ($1.63\times$) và đẩy `ROC-AUC` từ `0.8485` lên `0.9656`. Ngược lại, `Demographic & Context` giảm hơn **3 lần** từ **`18.10%`** xuống **`5.45%`**, khẳng định nỗ lực học tập trong khóa hoàn toàn áp đảo xuất phát điểm nhân khẩu học.

---

## 5. Ngưỡng Rủi ro Sư phạm qua 4 Mốc ($\phi = 0$ & $\tau^*_k$)

Trích xuất đồng bộ **ngưỡng đảo dấu Exact TreeSHAP ($\phi = 0$)** trên toàn bộ tập OOF cho **5 đặc trưng hành vi – nhận thức chủ chốt** cùng **ngưỡng quyết định nhạy chi phí $\bar{\tau}^*_k$** và **4 phân tầng rủi ro** qua cả 4 mốc (`25%, 50%, 75%, 100%`):

| Đặc trưng Chủ chốt (Đơn vị) | Ngưỡng đảo dấu $\phi=0$ (`25% / 50% / 75% / 100%`) | Quy luật Ngưỡng Rủi ro Sư phạm |
|---|---|---|
| **`weighted_avg_score`** (`0–100` điểm) | `62.90 / 69.11 / 68.58 / 69.02` điểm | Ranh giới bảo vệ ổn định quanh `62.9–69.1` điểm; dưới ngưỡng này $\phi > 0$ đẩy tăng rủi ro |
| **`submission_rate`** (`0–1` tỷ lệ nộp) | `0.90 / 0.85 / 0.89 / 0.80` | Cần duy trì $\ge 80\%$--$90\%$ bài nộp đúng tiến độ để giữ tác động bảo vệ ($\phi < 0$) |
| **`days_since_last_activity`** (ngày vắng) | `7.28 / 15.23 / 28.22 / 38.99` ngày | Ngưỡng cảnh báo vắng mặt dịch chuyển động theo tiến độ khóa học (`7.3 → 39.0` ngày) |
| **`consistency_score`** (`[0, 1]` Shannon) | `0.82 / 0.82 / 0.81 / 0.78` | Ngưỡng đều đặn bất biến quanh `0.78–0.82` xuyên suốt cả 4 mốc |
| **`max_inactivity_streak`** (ngày ngưng) | `16.18 / 30.99 / 33.78 / 57.04` ngày | Chuỗi ngưng tương tác vượt `16.2 → 57.0` ngày kích hoạt tín hiệu rủi ro dương |

**Ngưỡng quyết định phân loại $\bar{\tau}^*_k$ & 4 Phân tầng Rủi ro:**
- Ngưỡng tối ưu 5-Fold trung bình theo mốc: **`0.344`** (`25%`, Fold `0.33–0.36`), **`0.354`** (`50%`, Fold `0.33–0.38`), **`0.428`** (`75%`, Fold `0.34–0.51`), **`0.402`** (`100%`, Fold `0.36–0.49`).
- Bốn phân tầng rủi ro đơn điệu theo $P = \widehat{P}(\text{At-Risk} \mid x)$ và $\tau$: **An toàn** ($P < 0.65\,\tau$), **Theo dõi** ($0.65\,\tau \le P < \tau$), **Nguy cơ Cao** ($\tau \le P < \tau + 0.50(1 - \tau)$), và **Nguy cơ Rất cao** ($P \ge \tau + 0.50(1 - \tau)$).

> **Hàm ý cảnh báo sớm:** Các chỉ số chất lượng và đều đặn (`weighted_avg_score` `~62.9–69.1`, `submission_rate` `0.80–0.90`, `consistency_score` `0.78–0.82`) giữ ngưỡng ổn định, trong khi các chỉ số vắng mặt (`days_since_last_activity` `7.28 → 38.99`, `max_inactivity_streak` `16.18 → 57.04`) cần áp dụng ngưỡng động tăng dần theo mốc thời gian.

---

## 6. Giải thích Cục bộ (Local XAI): 16 Case Studies & Quỹ đạo Cá nhân

### 6.1. Phân tích 16 Case Studies OOF & Quỹ đạo Dọc Thời gian (`25% -> 100%`)

Bốn góc Ma trận Nhầm lẫn OOF (`TP, FP, TN, FN`) được giải thích bằng **Exact TreeSHAP Waterfall** tại cả 4 mốc (Hình 45 -- Hình 48):
- **25%:** `TP` `#399203` (`DDD-2014B`, `Withdrawn`, Fold 3 $\tau^*_3=0.36$, $P=0.9000, f=+2.1970$), `FP` `#508068` (`FFF-2013B`, `Pass`, Fold 3, $P=0.7199, f=+0.9438$), `TN` `#604378` (`EEE-2013J`, `Pass`, Fold 4, $P=0.0600, f=-2.7515$), `FN` `#294112` (`CCC-2014J`, `Fail`, Fold 1, $P=0.1601, f=-1.6577$).
- **50%:** `TP` `#631978` (`GGG-2014B`, `Fail`, Fold 3 $\tau^*_3=0.35$, $P=0.9000, f=+2.1970$), `FP` `#633467` (`DDD-2014B`, `Pass`, Fold 5, $P=0.7186, f=+0.9375$), `TN` `#172965` (`DDD-2014J`, `Pass`, Fold 1, $P=0.0600, f=-2.7511$), `FN` `#678777` (`BBB-2014J`, `Withdrawn`, Fold 3, $P=0.1600, f=-1.6581$).
- **75%:** `TP` `#609837` (`GGG-2013J`, `Fail`, Fold 4 $\tau^*_4=0.42$, $P=0.9000, f=+2.1968$), `FP` `#387009` (`CCC-2014B`, `Pass`, Fold 4, $P=0.7189, f=+0.9390$), `TN` `#313756` (`FFF-2014B`, `Pass`, Fold 1, $P=0.0600, f=-2.7512$), `FN` `#559551` (`EEE-2013J`, `Fail`, Fold 4, $P=0.1601, f=-1.6572$).
- **100%:** `TP` `#186988` (`BBB-2013B`, `Fail`, Fold 5 $\tau^*_5=0.36$, $P=0.8994, f=+2.1910$), `FP` `#625067` (`CCC-2014J`, `Pass`, Fold 3, $P=0.7194, f=+0.9413$), `TN` `#656496` (`DDD-2014J`, `Pass`, Fold 2, $P=0.0601, f=-2.7503$), `FN` `#536726` (`BBB-2013B`, `Fail`, Fold 5, $P=0.1617, f=-1.6455$).

**Quỹ đạo dọc thời gian SV `#604918` (`FFF-2013J`, `Fail`):** `25%` (Fold 5 $\tau^*_5=0.35$, $P=0.3017$, $f=-0.8392$, an toàn nhờ `weighted_avg_score=81.0` $\phi=-0.2314$) $\rightarrow$ `50%` (Fold 3 $\tau^*_3=0.35$, $P=0.9701$, $f=+3.4809$, bị gắn cờ do `days_since_last_activity=60.0` $\phi=+1.1808$ và `submission_rate=0.50` $\phi=+1.1493$) $\rightarrow$ `75%` (Fold 4 $\tau^*_4=0.42$, $P=0.9963$, $f=+5.5830$, `days_since_last_activity=127.0` $\phi=+2.5129$) $\rightarrow$ `100%` (Fold 3 $\tau^*_3=0.36$, $P=0.9976$, $f=+6.0487$, `max_inactivity_streak=194.0` $\phi=+1.7680$).

![Hình 45: Exact TreeSHAP Waterfall cho 4 Case Studies (TP, FP, TN, FN) tại Mốc 25%](figures/45_week8_local_waterfall_25pct.png)

![Hình 46: Exact TreeSHAP Waterfall cho 4 Case Studies (TP, FP, TN, FN) tại Mốc 50%](figures/46_week8_local_waterfall_50pct.png)

![Hình 47: Exact TreeSHAP Waterfall cho 4 Case Studies (TP, FP, TN, FN) tại Mốc 75%](figures/47_week8_local_waterfall_75pct.png)

![Hình 48: Exact TreeSHAP Waterfall cho 4 Case Studies (TP, FP, TN, FN) tại Mốc 100%](figures/48_week8_local_waterfall_100pct.png)

---

## 7. Ứng dụng Demo Tương tác Streamlit Đa mốc (`demo/app.py`)

Ứng dụng [`demo/app.py`](file:///c:/Users/mrore/Project_I/demo/app.py) đóng gói đồng bộ lớp tiền xử lý `OULAD5FoldCVEngine` ($114$ cột) và gói 5-Fold OOF đa mốc [`models/best_model_5fold_4milestones.joblib`](file:///c:/Users/mrore/Project_I/models/best_model_5fold_4milestones.joblib) với **0% Data Leakage** trên cả chế độ `Dynamic Active` lẫn `Full Cohort` (`N=32,593`, dùng held-out `StratifiedGroupKFold` / `id_student % 5` thay vì `full_model`, đạt OOF `AUC = 0.9020, 0.9490, 0.9742, 0.9845`):

### 7.1. Ba Tab Chức năng Cốt lõi & Tra cứu Toàn diện

| Tab | Tên Chức năng | Thành phần Tương tác & Giá trị Thực tiễn |
|:---:|---|---|
| **1** | **Tổng quan & XAI** | 5 thẻ KPI trực tiếp theo mốc (`25%`: `26,248` lượt / `23,904` SV, `12,380` cảnh báo `47.2%`, `AUC=0.8484`; `50%`: `24,601` / `9,448` `38.4%`, `AUC=0.9070`; `75%`: `23,159` / `7,115` `30.7%`, `AUC=0.9460`; `100%`: `22,522` / `6,627` `29.4%`, `AUC=0.9655`), Donut 4 tầng rủi ro co giãn đơn điệu theo $\tau$, Ma trận nhầm lẫn động, và bảng **Top 10 Grouped OHE Consensus XAI + Spearman**. |
| **2** | **Ưu tiên Can thiệp & Cold-Start CSV Upload** | Tìm kiếm theo `id_student`, lọc đa mức rủi ro, xuất `.csv` (UTF-8 BOM) và bộ mở rộng **Dự báo Lô Sinh viên Mới (`score_cold_start_batch`)** cho phép tải mẫu CSV chuẩn, upload CSV ngoài (kể cả tối thiểu 4 cột `Cold-Start`) để chấm điểm 5-Fold Ensemble + Top-3 Exact TreeSHAP + khuyến nghị sư phạm. |
| **3** | **Hồ sơ SV (ID) — Tra cứu Toàn cục** | Tra cứu độc lập bộ lọc Sidebar trên toàn bộ `32,593` lượt đăng ký / `28,785` sinh viên (`Full Cohort` 5-Fold OOF 0% rò rỉ), gồm 5 khối: (1) Nhân khẩu học & tất cả khóa học đăng ký; (2) Quỹ đạo 4 mốc, Exact TreeSHAP Top 15 & Radar SEDL+SRL; (3) Toàn bộ bài đánh giá (`assessments` × `studentAssessment`); (4) Chuỗi thời gian VLE ngày/tuần & phân rã 20 loại hoạt động (`studentVle.csv` lọc theo ID); (5) Kho 113 đặc trưng đa mốc + 114 biến In-Fold + tải JSON/CSV. |

### 7.2. Đóng gói & Kiểm thử Vận hành

- **Đóng gói tương thích:** [`requirements.txt`](file:///c:/Users/mrore/Project_I/requirements.txt) ghim `streamlit>=1.50.0,<2.0.0` (kiểm chứng trên `streamlit 1.66.0`), `xgboost`, `lightgbm`, `catboost`, `shap`, `plotly` trên Python 3.12.10; [`demo/app.py`](file:///c:/Users/mrore/Project_I/demo/app.py) dùng hàm `st_width_kwargs()` tương thích chéo phiên bản.
- **Kiểm thử thực tế (Live & Automated Verification):** Toàn bộ **11/11 Unit Tests** trong `07_model_explanation.ipynb` PASSED; kiểm thử `streamlit.testing.v1.AppTest` xác nhận `Full Cohort` (`N=32,593`) có `0` chồng lấn `id_student` trên cả 5 fold, Tab 3 tra cứu chính xác các ca biên (`504824`, `11391`, `584077`, `292923`, rỗng/không hợp lệ), và ứng dụng chạy qua toàn bộ 3 Tab với `0` ngoại lệ (Hình 52).

![Hình 52: Giao diện Thực tế Hệ thống Cảnh báo Sớm Sinh viên và Giải thích XAI Đa mốc trên Streamlit](figures/52_week8_streamlit_dashboard_overview.png)

---

## 8. Đối chiếu Tiêu chí Hoàn thành (DoD) Tuần 8 & Tuân thủ `AGENTS.md`

| Tiêu chí Deliverable Tuần 8 | Kết quả Thực tế Đạt được | Trạng thái |
|---|---|---|
| **Notebook `07_model_explanation.ipynb` tự chủ 100% (4 mốc)** | Chạy tuần tự 14 cells (`0` lỗi), **11/11 Unit Tests PASSED** | **HOÀN THÀNH** |
| **3 Kỹ thuật XAI + OHE Grouping + Ngưỡng Rủi ro ($\phi=0, \tau^*_k$)** | Đủ 4 mốc ($96{,}530$ OOF, SHAP err $\le 3.91\times 10^{-7}$) + 16 Case Studies & quỹ đạo SV `#604918` | **HOÀN THÀNH** |
| **Top 10 Grouped, 16 Case Studies, Quỹ đạo & Adapted SEDL** | Xuất bảng đồng thuận 94 biến gốc, 16 Case Studies, SV `#604918`, Adapted 3D-SEDL | **HOÀN THÀNH** |
| **Ứng dụng Streamlit `demo/app.py` (3 Tab + Hồ sơ SV ID + Cold-Start CSV)** | 3 Tab OOF 4 mốc (kể cả Full Cohort OOF & Tab 3 tra cứu Hồ sơ SV theo ID), `AppTest` 0 lỗi, Hình 52 | **HOÀN THÀNH** |
| **Hình vẽ chuyên sâu (Hình 38–41, 45–48, 52)** | 9 hình PNG đa mốc chất lượng cao ($\le 4$ biểu đồ con/hình) tại `reports/figures/` | **HOÀN THÀNH** |
| **Tuân thủ `AGENTS.md`** | 0 thư mục `src/`, 0 script rác, 0 file `.json/.csv` trong `reports/`, 0 đại từ tập thể | **ĐẠT 100%** |

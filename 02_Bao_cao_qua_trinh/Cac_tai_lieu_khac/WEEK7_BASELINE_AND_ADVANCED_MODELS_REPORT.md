# BÁO CÁO KỸ THUẬT TUẦN 7: XÂY DỰNG MÔ HÌNH BASELINE, NÂNG CAO & ĐÁNH GIÁ 5-FOLD STRATIFIED GROUP CV

**Giai đoạn:** Tuần 7 (Gộp Tuần 7 & Tuần 8 theo kế hoạch rút gọn 3 tuần)  
**Ngày hoàn thành:** 19/11/2026  
**Notebooks tự chủ thực thi:** [`05_baseline_models.ipynb`](file:///c:/Users/mrore/Project_I/notebooks/05_baseline_models.ipynb) | [`06_advanced_models.ipynb`](file:///c:/Users/mrore/Project_I/notebooks/06_advanced_models.ipynb)  
**Artifacts đầu ra:** [`week7_baseline_cv_metrics.json`](file:///c:/Users/mrore/Project_I/data/processed/week7_modeling/week7_baseline_cv_metrics.json) | [`week7_experiment_metrics.json`](file:///c:/Users/mrore/Project_I/data/processed/week7_modeling/week7_experiment_metrics.json) | [`week7_cv_results_summary.csv`](file:///c:/Users/mrore/Project_I/data/processed/week7_modeling/week7_cv_results_summary.csv) | [`best_model.pkl`](file:///c:/Users/mrore/Project_I/models/best_model.pkl) | [`best_model_5fold_ensemble.joblib`](file:///c:/Users/mrore/Project_I/models/best_model_5fold_ensemble.joblib) | [`best_model_metadata.json`](file:///c:/Users/mrore/Project_I/models/best_model_metadata.json)

---

## 1. Tóm tắt Điều hành (Executive Summary)

Tuần 7 triển khai toàn bộ hệ thống huấn luyện, đối sánh và tối ưu hóa mô hình dự đoán sớm sinh viên có nguy cơ trượt/bỏ học (`At-Risk` = `Fail` + `Withdrawn`) trên bộ đặc trưng 114 chiều đã mã hóa (`week6_advanced`: `84` biến số học, `3` biến thứ bậc, `24` biến One-Hot và `3` cờ thiếu dữ liệu). Điểm đột phá phương pháp luận của Tuần 7 là chuyển đổi từ đánh giá một lần chia (**Single Train/Val/Test Split**) sang **5-Fold Stratified Group Cross-Validation** (`StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`) gom nhóm nghiêm ngặt theo `id_student` và tiền xử lý **In-Fold Zero Data Leakage**.

Các kết quả cốt lõi đạt được:
1. **Kiểm chứng Không rò rỉ Sinh viên & Không "Ăn may" (Zero Leakage & Anti-Luck Proof):** Trên cohort trọng tâm cảnh báo sớm **`25% dynamic_active`** ($N = 26,248$, tỷ lệ `At-Risk = 41.39%`), cả 5 Fold chia đều xấp xỉ 20.0% (`5,251 / 5,249 / 5,249 / 5,249 / 5,250` bản ghi) với **0 sinh viên trùng lặp giữa Train và Test ở mọi Fold**. Thử nghiệm Single Split qua 5 random seeds (`1, 7, 42, 123, 2026`) cho thấy `Recall` dao động **2.73 điểm %** (`0.6960–0.7233`) với Logistic Regression và **2.77 điểm %** (`0.6601–0.6878`) với Random Forest — khẳng định 5-Fold OOF CV là bắt buộc để báo cáo độ tin cậy `Mean ± SD`.
2. **Đối sánh Toàn diện 10 Mô hình (5 Baseline vs 5 Advanced) qua cả 4 Mốc (`25% -> 100%`):** Trên 5-Fold CV mốc `25% dynamic_active` (ngưỡng mặc định $\tau = 0.50$), 4/5 mô hình nâng cao chiếm trọn Top 4 về khả năng phân tách `ROC-AUC`, dẫn đầu là **`Ensemble / Stacking`** (`GroupKFold(3)` nội bộ chống rò rỉ sinh viên và meta-LR không trọng số hiệu chuẩn: `ROC-AUC = 0.8494 ± 0.0036`, `F1 = 0.7172 ± 0.0083`, `Brier = 0.1521`) và **`CatBoost / HistGBM`** (`CatBoostClassifier 1.2.10` nguyên bản: `ROC-AUC = 0.8489 ± 0.0035`, `F1 = 0.7236 ± 0.0069`), vượt có ý nghĩa thống kê so với cả hai Baseline mạnh nhất là `Logistic Regression` ($p_{\text{AUC}} = 0.0098$) và `Random Forest` ($p_{\text{AUC}} = 0.00012$ theo Paired $t$-test 5-Fold). Mở rộng ra đủ 4 mốc (`25%`, `50%`, `75%`, `100%`), Top 4 Advanced tiếp tục giữ trọn 4 hạng đầu về `ROC-AUC` ở mọi giai đoạn (`0.8494` ở 25% $\rightarrow$ `0.9082` ở 50% $\rightarrow$ `0.9458` ở 75% $\rightarrow$ `0.9653` ở 100%).
3. **Nested 5-Fold × 3-Fold Tuning, Hiệu chuẩn Xác suất (`scale_pos_weight=1.0`) & Ngưỡng In-Fold $\tau^*_k$ Vượt Chuẩn (DoD):** Áp dụng tối ưu siêu tham số vòng trong (`StratifiedGroupKFold(n_splits=3)`, `n_iter=12`, chọn tham số đồng thuận bằng **`inner_cv_roc_auc`** — **0% chạm vào outer Test fold**) kết hợp tìm ngưỡng $\tau^*_k$ tối đa hóa `F1` với $\text{Recall}_{\text{inner}} \ge 0.77$ hoàn toàn bên trong `Train Fold k`:
   - Tại đánh giá đồng nhất trên 4 mốc bằng bộ tham số đồng thuận (mốc **`25% dynamic_active`**): **`Ensemble / Stacking (Tuned)`** đạt `AUC = 0.8490 ± 0.0040`, `Recall = 0.7833 ± 0.0394`, `F1 = 0.7250 ± 0.0051`; **`XGBoost (Tuned)`** *(mô hình cây đơn giải thích hiệu chuẩn tốt nhất với `scale_pos_weight=1.0`, `prob_bias = -0.0005`, `Brier = 0.1510`, lưu tại [`models/best_model.pkl`](file:///c:/Users/mrore/Project_I/models/best_model.pkl))* đạt `AUC = 0.8485 ± 0.0043`, `Recall = 0.7750 ± 0.0161`, `F1 = 0.7244 ± 0.0069` ($\bar{\tau}^* = 0.344 \pm 0.013$); **`CatBoost / HistGBM (Tuned)`** đạt `AUC = 0.8484 ± 0.0036`, `Recall = 0.7814 ± 0.0252`, `F1 = 0.7247 ± 0.0071`; **`LightGBM (Tuned)`** đạt `AUC = 0.8478 ± 0.0036`, `Recall = 0.7796 ± 0.0217`, `F1 = 0.7237 ± 0.0051`. Toàn bộ **100% mô hình tinh chỉnh đều vượt mục tiêu Đề cương** (`AUC >= 0.80`, `Recall >= 0.75`, `F1 >= 0.70`) ngay từ 1/4 học kỳ!
4. **Kiểm định Tổng quát hóa Out-of-Time (`2014J`) & Leave-One-Module-Out (LOMO):** Vượt kiểm định triển khai thực tế trên kỳ tương lai `2014J` (`25%`: `AUC = 0.8218, Recall = 0.7573, F1 = 0.6786` tại $\tau_{\text{hist}} = 0.34$; `50%`: `AUC = 0.8807, Recall = 0.8110, F1 = 0.7110`) và trên cả 7 học phần chưa từng thấy `AAA`–`GGG` (`mean AUC = 0.8220, mean Recall = 0.7773`).
5. **Kiểm thử Tự động 100% PASS:** `05_baseline_models.ipynb` đạt **8/8 Unit Tests PASSED** (`13.908s`); `06_advanced_models.ipynb` đạt **12/12 Unit Tests PASSED** (`1.141s`, tổng **20/20** kiểm thử đạt).

---

## 2. Thiết kế Thực nghiệm 5-Fold Stratified Group CV & Chống Rò rỉ Dữ liệu

### 2.1. Kiến trúc Chia Fold & Bảng Kiểm định 5 Fold (`25% dynamic_active`)

Do trong bộ dữ liệu OULAD có nhiều sinh viên đăng ký lặp lại ở nhiều khóa học hoặc nhiều kỳ khác nhau, việc chia ngẫu nhiên theo dòng sẽ khiến cùng một `id_student` xuất hiện đồng thời trong Train và Test (rò rỉ thông tin nhân khẩu học và hành vi cá nhân). Vì vậy, cả hai notebook sử dụng **`StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`** nhóm theo `id_student`.

Mọi bước tiền xử lý biến thiên theo phân phối dữ liệu (**Median/Mode Imputation, IQR Winsorization $[0, Q_3 + 3.0\text{IQR}]$ của Tukey trên các biến không âm — giữ nguyên dấu âm `clicks_trend`, `log1p`, `OneHotEncoder(handle_unknown='ignore')`, `RobustScaler`**) đều được đóng gói trong pipeline **`InFoldLeakageFreePreprocessor`** chỉ `fit()` trên `Train Fold k` ($80\%$) rồi `transform()` sang `Test Fold k` ($20\%$).

| Fold kiểm thử ($k$) | Số mẫu Train | Số mẫu Test | Tỷ lệ Test (%) | Số `id_student` Train | Số `id_student` Test | Tỷ lệ At-Risk Train | Tỷ lệ At-Risk Test | Trùng lặp Sinh viên |
|:---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| **Fold 1** | 20,997 | 5,251 | 20.01% | 19,112 | 4,792 | 41.38% | 41.40% | **0** |
| **Fold 2** | 20,999 | 5,249 | 20.00% | 19,122 | 4,782 | 41.39% | 41.38% | **0** |
| **Fold 3** | 20,999 | 5,249 | 20.00% | 19,132 | 4,772 | 41.39% | 41.38% | **0** |
| **Fold 4** | 20,999 | 5,249 | 20.00% | 19,127 | 4,777 | 41.39% | 41.38% | **0** |
| **Fold 5** | 20,998 | 5,250 | 20.00% | 19,123 | 4,781 | 41.38% | 41.39% | **0** |
| **Tổng OOF** | — | **26,248** | **100.00%** | — | **23,904*** | — | **41.39%** | **0 ở 5/5 Fold** |

*\*Ghi chú: 23,904 là tổng số ID duy nhất trong các Test Fold rời rạc ($4,792 + 4,782 + 4,772 + 4,777 + 4,781$); tổng số bản ghi OOF (Out-of-Fold) kiểm thử độc lập đạt đúng 100% $N = 26,248$ lượt đăng ký.*

![Kiến trúc 5-Fold CV và So sánh 5 Mô hình Baseline](figures/31_week7_5fold_cv_architecture_and_baseline_comparison.png)

### 2.2. Bằng chứng Thực nghiệm: Single Split vs. 5-Fold CV ("Tránh Ăn may")

Khi thực nghiệm chia ngẫu nhiên một lần 80/20 (nhóm theo `id_student`) với 5 seed (`seed = 1, 7, 42, 123, 2026`) tại mốc `25% dynamic_active`:

| Chiến lược đánh giá | Logistic Regression (`Recall / F1 / ROC-AUC`) | Random Forest (`Recall / F1 / ROC-AUC`) |
|---|---|---|
| Single Split (`seed=1`) | `0.7233 / 0.7275 / 0.8498` | `0.6878 / 0.7198 / 0.8489` |
| Single Split (`seed=7`) | `0.7084 / 0.7169 / 0.8441` | `0.6748 / 0.7125 / 0.8451` |
| Single Split (`seed=42`) | `0.6960 / 0.7095 / 0.8429` | `0.6601 / 0.7021 / 0.8422` |
| Single Split (`seed=123`) | `0.6964 / 0.7116 / 0.8410` | `0.6601 / 0.7072 / 0.8409` |
| Single Split (`seed=2026`) | `0.7192 / 0.7228 / 0.8460` | `0.6814 / 0.7126 / 0.8434` |
| **Biên độ dao động (Max - Min)** | **`2.73% Recall / 1.80% F1 / 0.88% AUC`** | **`2.77% Recall / 1.77% F1 / 0.80% AUC`** |
| **5-Fold OOF CV (`Mean ± SD`)** | **`0.7137 ± 0.0104 / 0.7203 ± 0.0078 / 0.8445 ± 0.0026`** | **`0.6743 ± 0.0092 / 0.7110 ± 0.0057 / 0.8416 ± 0.0046`** |

Nếu chỉ báo cáo một lần chia may mắn như `seed=1`, kết quả sẽ dao động gần **+1.0% đến +2.8% Recall** so với năng lực tổng quát hóa thực tế trên 100% sinh viên. Giao thức **5-Fold Stratified Group CV** triệt tiêu hoàn toàn rủi ro này.

---

## 3. Giai đoạn 7A: Kết quả 5 Mô hình Baseline (5-Fold CV)

### 3.1. Hiệu năng Tổng hợp 5 Mô hình Baseline tại Mốc Trọng tâm `25% dynamic_active` ($\tau = 0.50$)

| Thứ hạng (AUC) | Mô hình Baseline | Accuracy (`Mean ± SD`) | Precision (`Mean ± SD`) | Recall (`Mean ± SD`) | F1-Score (`Mean ± SD`) | ROC-AUC (`Mean ± SD`) | PR-AUC (`Mean ± SD`) | Brier Score | Thời gian/Fold |
|:---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **Logistic Regression** | `0.7706 ± 0.0067` | `0.7271 ± 0.0100` | **`0.7137 ± 0.0104`** | **`0.7203 ± 0.0078`** | **`0.8445 ± 0.0026`** | **`0.8234 ± 0.0056`** | **`0.1568 ± 0.0020`** | `0.967s` |
| **2** | **Random Forest** | **`0.7732 ± 0.0043`** | `0.7520 ± 0.0078` | `0.6743 ± 0.0092` | `0.7110 ± 0.0057` | `0.8416 ± 0.0046` | `0.8200 ± 0.0061` | `0.1570 ± 0.0021` | `1.524s` |
| **3** | **SVM** | `0.7519 ± 0.0083` | **`0.8554 ± 0.0079`** | `0.4821 ± 0.0220` | `0.6164 ± 0.0185` | `0.8188 ± 0.0045` | `0.7973 ± 0.0058` | `0.1827 ± 0.0041` | `3.955s` |
| **4** | **Decision Tree** | `0.7376 ± 0.0081` | `0.6923 ± 0.0153` | `0.6603 ± 0.0288` | `0.6755 ± 0.0129` | `0.8108 ± 0.0061` | `0.7795 ± 0.0076` | `0.1737 ± 0.0024` | `0.611s` |
| **5** | **KNN** | `0.7553 ± 0.0045` | `0.8014 ± 0.0101` | `0.5436 ± 0.0148` | `0.6477 ± 0.0096` | `0.8065 ± 0.0060` | `0.7858 ± 0.0073` | `0.1710 ± 0.0028` | `0.502s` |

### 3.2. Chi tiết Từng Fold (Fold 1–5) của 3 Baseline Tốt nhất Được Chọn (`25% dynamic_active`)

| Mô hình | Chỉ số | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean ± SD |
|---|---|---:|---:|---:|---:|---:|---:|
| **Logistic Regression** | ROC-AUC | 0.8429 | 0.8416 | 0.8439 | 0.8480 | 0.8461 | `0.8445 ± 0.0026` |
| **Logistic Regression** | Recall | 0.6960 | 0.7233 | 0.7169 | 0.7164 | 0.7161 | `0.7137 ± 0.0104` |
| **Logistic Regression** | F1-Score | 0.7095 | 0.7260 | 0.7149 | 0.7281 | 0.7230 | `0.7203 ± 0.0078` |
| **Random Forest** | ROC-AUC | 0.8422 | 0.8357 | 0.8422 | 0.8483 | 0.8395 | `0.8416 ± 0.0046` |
| **Random Forest** | Recall | 0.6601 | 0.6786 | 0.6846 | 0.6768 | 0.6714 | `0.6743 ± 0.0092` |
| **Random Forest** | F1-Score | 0.7021 | 0.7104 | 0.7137 | 0.7174 | 0.7115 | `0.7110 ± 0.0057` |
| **SVM** | ROC-AUC | 0.8127 | 0.8234 | 0.8166 | 0.8231 | 0.8181 | `0.8188 ± 0.0045` |
| **SVM** | Recall | 0.4549 | 0.5078 | 0.4991 | 0.4820 | 0.4666 | `0.4821 ± 0.0220` |
| **SVM** | F1-Score | 0.5919 | 0.6368 | 0.6297 | 0.6199 | 0.6039 | `0.6164 ± 0.0185` |

> **Nhận xét chọn lọc Top-3 Baseline:** **`Logistic Regression`**, **`Random Forest`** và **`SVM`** đạt ROC-AUC cao nhất và ổn định nhất trong nhóm Baseline, được chọn làm cột mốc đối chiếu và tham gia kiến trúc Stacking ở Giai đoạn 7B. Tuy nhiên, tại ngưỡng mặc định $\tau = 0.50$, **chưa có Baseline nào đạt `Recall >= 0.75`** ở mốc 25% (`Logistic Regression = 0.7137`, `Random Forest = 0.6743`, `SVM = 0.4821`), khẳng định nhu cầu cấp thiết phải dùng mô hình Gradient Boosting phi tuyến và tối ưu ngưỡng cảnh báo In-Fold.

![Ma trận Nhầm lẫn OOF 5 Mô hình Baseline](figures/32_week7_baseline_oof_confusion_matrices.png)

![Đường cong ROC và Precision-Recall OOF 5 Mô hình Baseline](figures/33_week7_baseline_roc_and_pr_curves_5fold.png)

### 3.3. Phân tích Lỗi OOF (Error Analysis) trên 100% Sinh viên (`25% dynamic_active`)

Khi gộp toàn bộ dự đoán Out-of-Fold ($N = 26,248 = 15,385 \text{ Safe} + 10,863 \text{ At-Risk}$):
- **Logistic Regression OOF:** `TN = 12,474`, `FP = 2,911`, `FN = 3,110`, `TP = 7,753`. Trong `3,110` ca bị bỏ sót (`FN`), có **`1,875` sinh viên `Fail` (60.3%)** và **`1,235` sinh viên `Withdrawn` (39.7%)**. Trong `2,911` ca báo nhầm (`FP`), có `2,804` ca `Pass` và `107` ca `Distinction`.
- **Random Forest OOF:** `TN = 12,969`, `FP = 2,416`, `FN = 3,538`, `TP = 7,325` (`FN`: `2,153 Fail + 1,385 Withdrawn`; `FP`: `2,320 Pass + 96 Distinction`).
- **SVM OOF:** `TN = 14,500`, `FP = 885`, `FN = 5,626`, `TP = 5,237` — quá bảo thủ (Precision `0.8554`, bỏ sót tới `51.8%` ca nguy cơ).
- **Chân dung nhóm Bị bỏ sót (False Negative) của Logistic Regression & Random Forest:** Sinh viên nhóm `FN` có hành vi ở 25% đầu khóa trông rất giống nhóm an toàn (`Logistic Regression FN`: `total_clicks = 660.1`, `active_days = 29.5`, `submission_rate = 0.930`, `days_since_last_activity = 3.49`; `Random Forest FN`: `total_clicks = 654.5`, `active_days = 29.2`, `submission_rate = 0.926`, `days_since_last_activity = 4.06`). Những sinh viên này chỉ bắt đầu sa sút **sau mốc 25%** (về sau mới trượt hoặc bỏ học muộn), lý giải vì sao khi mở rộng sang mốc 50%–100%, tỷ lệ phát hiện vọt lên trên `80%–91%`.

### 3.4. Diễn biến 5 Mô hình Baseline qua 4 Mốc Thời gian (`25% -> 50% -> 75% -> 100%`, `dynamic_active`, $\tau = 0.50$)

| Mô hình Baseline | 25% (`AUC / F1 / Rec`) | 50% (`AUC / F1 / Rec`) | 75% (`AUC / F1 / Rec`) | 100% (`AUC / F1 / Rec`) |
|---|---|---|---|---|
| **Logistic Regression** | **`0.8445 / 0.7203 / 0.7137`** | **`0.9049 / 0.7779 / 0.7819`** | `0.9424 / 0.8185` / **`0.8320`** | `0.9619 / 0.8520` / **`0.8612`** |
| **Random Forest** | `0.8416 / 0.7110 / 0.6743` | `0.9042 / 0.7758 / 0.7451` | **`0.9441 / 0.8274`** / `0.8012` | **`0.9635 / 0.8623`** / `0.8281` |
| **SVM** | `0.8188 / 0.6164 / 0.4821` | `0.8875 / 0.7407 / 0.6453` | `0.9357 / 0.8034 / 0.7156` | `0.9584 / 0.8337 / 0.7252` |
| **Decision Tree** | `0.8108 / 0.6755 / 0.6603` | `0.8798 / 0.7552 / 0.7482` | `0.9262 / 0.8054 / 0.8190` | `0.9459 / 0.8304 / 0.8464` |
| **KNN** | `0.8065 / 0.6477 / 0.5436` | `0.8759 / 0.7152 / 0.6042` | `0.9206 / 0.7744 / 0.6615` | `0.9433 / 0.8199 / 0.7093` |

---

## 4. Giai đoạn 7B: 5 Mô hình Nâng cao, Đối sánh 10 Mô hình & Kiểm định Thống kê

### 4.1. Lưu ý Kiến trúc Quan trọng: `StackingClassifier` & `CatBoostClassifier`

1. **Khắc phục Rò rỉ Nhóm Sinh viên trong `StackingClassifier`:** Các tệp snapshot `features_snapshot_*.csv` được lưu theo thứ tự `code_module` (`AAA -> GGG`). Thay cho mặc định `StratifiedKFold(shuffle=False)` (vừa lệch môn vừa có thể cho cùng một `id_student` nằm ở hai phía inner OOF), kiến trúc Stacking hiện dùng **`GroupKFold(n_splits=3)` trên các khối sinh viên đã xáo trộn ngẫu nhiên với seed cố định** kết hợp `Logistic Regression` meta-learner **không đặt `class_weight='balanced'`** (bảo toàn hiệu chuẩn xác suất Brier `0.1521`) và 4 base estimators (`LightGBM`, `XGBoost`, `CatBoost`, `Random Forest`), đưa `Ensemble / Stacking` giữ vững **Hạng #1 ROC-AUC (`0.8494 ± 0.0036`)**.
2. **Kích hoạt `CatBoostClassifier 1.2.10` Nguyên bản:** Hệ thống đã cài đặt và nạp thành công thư viện `catboost==1.2.10` nguyên bản (`CatBoost Stat: Native CatBoostClassifier loaded successfully.`), đạt tốc độ chỉ `2.069s/Fold` ở mốc 25% (với `rsm=0.8, iterations=200`) và đứng **Hạng #2 toàn bảng (`ROC-AUC = 0.8489 ± 0.0035`)**.

### 4.2. Bảng Đối sánh Toàn diện 10 Mô hình (5-Fold CV, `25% dynamic_active`, $\tau = 0.50$)

| Hạng (AUC) | Mô hình | Phân nhóm | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Brier |
|:---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| **1** | **Ensemble / Stacking** | Advanced (7B) | **`0.7802 ± 0.0053`** | `0.7671 ± 0.0081` | `0.6736 ± 0.0133` | `0.7172 ± 0.0083` | **`0.8494 ± 0.0036`** | **`0.8291 ± 0.0047`** | **`0.1521`** |
| **2** | **CatBoost / HistGBM** | Advanced (7B) | `0.7740 ± 0.0063` | `0.7327 ± 0.0104` | **`0.7148 ± 0.0084`** | **`0.7236 ± 0.0069`** | `0.8489 ± 0.0035` | `0.8283 ± 0.0044` | `0.1545` |
| **3** | **XGBoost** | Advanced (7B) | `0.7736 ± 0.0059` | `0.7363 ± 0.0094` | `0.7058 ± 0.0127` | `0.7206 ± 0.0077` | `0.8477 ± 0.0031` | `0.8279 ± 0.0048` | `0.1540` |
| **4** | **LightGBM** | Advanced (7B) | `0.7730 ± 0.0044` | `0.7333 ± 0.0087` | `0.7099 ± 0.0070` | `0.7214 ± 0.0044` | `0.8471 ± 0.0028` | `0.8273 ± 0.0034` | `0.1545` |
| **5** | **Logistic Regression** | Baseline (7A) | `0.7706 ± 0.0067` | `0.7271 ± 0.0100` | `0.7137 ± 0.0104` | `0.7203 ± 0.0078` | `0.8445 ± 0.0026` | `0.8234 ± 0.0056` | `0.1568` |
| **6** | **Random Forest** | Baseline (7A) | `0.7732 ± 0.0043` | `0.7520 ± 0.0078` | `0.6743 ± 0.0092` | `0.7110 ± 0.0057` | `0.8416 ± 0.0046` | `0.8200 ± 0.0061` | `0.1570` |
| **7** | **Neural Network (MLP)** | Advanced (7B) | `0.7744 ± 0.0081` | `0.7671 ± 0.0160` | `0.6537 ± 0.0160` | `0.7057 ± 0.0106` | `0.8412 ± 0.0040` | `0.8207 ± 0.0071` | `0.1551` |
| **8** | **SVM** | Baseline (7A) | `0.7519 ± 0.0083` | **`0.8554 ± 0.0079`** | `0.4821 ± 0.0220` | `0.6164 ± 0.0185` | `0.8188 ± 0.0045` | `0.7973 ± 0.0058` | `0.1827` |
| **9** | **Decision Tree** | Baseline (7A) | `0.7376 ± 0.0081` | `0.6923 ± 0.0153` | `0.6603 ± 0.0288` | `0.6755 ± 0.0129` | `0.8108 ± 0.0061` | `0.7795 ± 0.0076` | `0.1737` |
| **10** | **KNN** | Baseline (7A) | `0.7553 ± 0.0045` | `0.8014 ± 0.0101` | `0.5436 ± 0.0148` | `0.6477 ± 0.0096` | `0.8065 ± 0.0060` | `0.7858 ± 0.0073` | `0.1710` |

![Đối sánh 10 Mô hình trên 5-Fold CV](figures/34_week7_baseline_vs_advanced_5fold_benchmark.png)

### 4.2b. Đối sánh Toàn diện 10 Mô hình qua cả 4 Mốc Thời gian (`25% -> 100%`, `dynamic_active`, $\tau = 0.50$)

| Mô hình | Nhóm | 25% (`AUC / F1`) | 50% (`AUC / F1`) | 75% (`AUC / F1`) | 100% (`AUC / F1`) |
|---|---|---:|---:|---:|---:|
| **Ensemble / Stacking** | Adv (7B) | **`0.8494`** / `0.7172` | `0.9073` / **`0.7810`** | `0.9456` / **`0.8289`** | **`0.9653`** / `0.8642` |
| **CatBoost / HistGBM** | Adv (7B) | `0.8489` / **`0.7236`** | **`0.9082`** / `0.7806` | **`0.9458`** / `0.8258` | `0.9652` / `0.8581` |
| **XGBoost** | Adv (7B) | `0.8477 / 0.7206` | `0.9057 / 0.7801` | `0.9453 / 0.8272` | `0.9652` / **`0.8644`** |
| **LightGBM** | Adv (7B) | `0.8471 / 0.7214` | `0.9057 / 0.7799` | `0.9452 / 0.8269` | **`0.9653`** / `0.8607` |
| **Random Forest** | Base (7A) | `0.8416 / 0.7110` | `0.9042 / 0.7758` | `0.9441 / 0.8274` | `0.9635 / 0.8623` |
| **Logistic Regression** | Base (7A) | `0.8445 / 0.7203` | `0.9049 / 0.7779` | `0.9424 / 0.8185` | `0.9619 / 0.8520` |
| **Neural Network (MLP)** | Adv (7B) | `0.8412 / 0.7057` | `0.8996 / 0.7653` | `0.9401 / 0.8186` | `0.9611 / 0.8554` |
| **SVM** | Base (7A) | `0.8188 / 0.6164` | `0.8875 / 0.7407` | `0.9357 / 0.8034` | `0.9584 / 0.8337` |
| **Decision Tree** | Base (7A) | `0.8108 / 0.6755` | `0.8798 / 0.7552` | `0.9262 / 0.8054` | `0.9459 / 0.8304` |
| **KNN** | Base (7A) | `0.8065 / 0.6477` | `0.8759 / 0.7152` | `0.9206 / 0.7744` | `0.9433 / 0.8199` |

![Tiến hóa ROC-AUC và Heatmap F1-Score của 10 Mô hình qua 4 Mốc](figures/37_week7_10models_4milestones_benchmark.png)

### 4.3. Kiểm định Ý nghĩa Thống kê (Paired $t$-test 5-Fold & McNemar OOF Test)

| Mô hình Nâng cao vs. Baseline | $\Delta \text{AUC}$ Mean | Paired $t$-test AUC ($p$) | $\Delta \text{F1}$ Mean | Paired $t$-test F1 ($p$) | McNemar OOF $\chi^2$ | McNemar $p$-value | Kết luận Thống kê |
|---|---:|---:|---:|---:|---:|---:|---|
| `Ensemble / Stacking` vs. `Random Forest` | `+0.0078` | **`0.000117`** ($p < 0.001$) | `+0.0062` | **`0.024120`** ($p < 0.05$) | **`30.6945`** | **`3.02e-08`** | Vượt trội cả 3 kiểm định! |
| `Ensemble / Stacking` vs. `Logistic Regression` | `+0.0049` | **`0.009822`** ($p < 0.01$) | `-0.0031` | `0.099315` | **`30.1152`** | **`4.07e-08`** | Vượt trội AUC & phân bố lỗi OOF |
| `CatBoost / HistGBM` vs. `Random Forest` | `+0.0074` | **`0.000289`** ($p < 0.001$) | `+0.0126` | **`0.004232`** ($p < 0.01$) | `0.2756` | `0.599583` | Vượt trội AUC & F1 rất ý nghĩa ($p < 0.01$) |
| `CatBoost / HistGBM` vs. `Logistic Regression` | `+0.0044` | **`0.013532`** ($p < 0.05$) | `+0.0033` | `0.151529` | **`4.0865`** | **`0.043226`** | Vượt trội AUC & phân bố lỗi OOF |
| `XGBoost` vs. `Random Forest` | `+0.0061` | **`0.001645`** ($p < 0.01$) | `+0.0096` | **`0.011953`** ($p < 0.05$) | `0.0531` | `0.817838` | Vượt trội AUC & F1 có ý nghĩa ($p < 0.05$) |
| `XGBoost` vs. `Logistic Regression` | `+0.0032` | **`0.007321`** ($p < 0.01$) | `+0.0003` | `0.897827` | `2.6828` | `0.101437` | Vượt trội AUC rất ý nghĩa ($p < 0.01$) |
| `LightGBM` vs. `Random Forest` | `+0.0055` | **`0.010379`** ($p < 0.05$) | `+0.0103` | **`0.017313`** ($p < 0.05$) | `0.0047` | `0.945129` | Vượt trội AUC & F1 có ý nghĩa ($p < 0.05$) |
| `LightGBM` vs. `Logistic Regression` | `+0.0026` | `0.067971` | `+0.0011` | `0.717138` | `1.7706` | `0.183306` | Nhỉnh hơn về AUC tại 25% ($\tau=0.50$) |

**Tổng hợp Kiểm định Paired $t$-test 5-Fold ($\Delta\text{AUC}$ / $p_{\text{AUC}}$) qua cả 4 Mốc (`25% -> 100%`):**

| Cặp Đối sánh | 25% ($\Delta\text{AUC}$ / $p$) | 50% ($\Delta\text{AUC}$ / $p$) | 75% ($\Delta\text{AUC}$ / $p$) | 100% ($\Delta\text{AUC}$ / $p$) |
|---|---:|---:|---:|---:|
| `Ensemble / Stacking` vs. `Random Forest` | `+0.0078` (**`0.000117`**) | `+0.0031` (**`0.000026`**) | `+0.0015` (**`0.000202`**) | `+0.0018` (**`0.003572`**) |
| `Ensemble / Stacking` vs. `Logistic Regression` | `+0.0049` (**`0.009822`**) | `+0.0024` (**`0.031799`**) | `+0.0032` (**`0.000680`**) | `+0.0034` (**`0.000263`**) |
| `CatBoost / HistGBM` vs. `Random Forest` | `+0.0074` (**`0.000289`**) | `+0.0040` (**`0.000483`**) | `+0.0017` (**`0.008838`**) | `+0.0017` (**`0.036490`**) |
| `CatBoost / HistGBM` vs. `Logistic Regression` | `+0.0044` (**`0.013532`**) | `+0.0033` (**`0.007717`**) | `+0.0035` (**`0.003884`**) | `+0.0033` (**`0.001538`**) |
| `XGBoost` vs. `Random Forest` | `+0.0061` (**`0.001645`**) | `+0.0016` (`0.101370`) | `+0.0011` (**`0.037176`**) | `+0.0017` (`0.070547`) |
| `XGBoost` vs. `Logistic Regression` | `+0.0032` (**`0.007321`**) | `+0.0009` (`0.194178`) | `+0.0029` (**`0.000010`**) | `+0.0033` (**`0.001001`**) |
| `LightGBM` vs. `Random Forest` | `+0.0055` (**`0.010379`**) | `+0.0016` (`0.053137`) | `+0.0011` (`0.1307`) | `+0.0018` (`0.067551`) |
| `LightGBM` vs. `Logistic Regression` | `+0.0026` (`0.067971`) | `+0.0009` (`0.267559`) | `+0.0028` (**`0.000188`**) | `+0.0034` (**`0.002232`**) |

*(Bổ sung McNemar OOF tại mốc `100%`: `Ensemble / Stacking` vs `Logistic Regression` $\chi^2=69.35, p=8.25\times 10^{-17}$; `XGBoost` vs `Logistic Regression` $\chi^2=52.61, p=4.08\times 10^{-13}$; `LightGBM` vs `Logistic Regression` $\chi^2=30.87, p=2.76\times 10^{-8}$; `CatBoost` vs `Random Forest` $\chi^2=26.85, p=2.20\times 10^{-7}$.)*

---

## 5. Nested 5-Fold × 3-Fold Hyperparameter Tuning, Hiệu chuẩn & Tối ưu Ngưỡng In-Fold ($\tau^*_k$)

Để giữ **Zero Data Leakage tuyệt đối**, siêu tham số và ngưỡng phân loại $\tau^*_k$ đều được tinh chỉnh **hoàn toàn bên trong Train Fold $k$** thông qua vòng lặp lồng `StratifiedGroupKFold(n_splits=3)` (`n_iter=12` mỗi fold ngoài, tổng 36 fits lồng/fold/mô hình), tối đa hóa F1 đồng thời ràng buộc $\text{Recall}_{\text{inner}} \ge 0.77$. Sau khi xác định `XGBoost (Tuned)` với `scale_pos_weight=1.0` giữ phân phối xác suất hiệu chuẩn tự nhiên (`prob_bias = -0.0005`, `Brier = 0.1510` so với `prob_bias = +0.0513, Brier = 0.1543` khi ép `scale_pos_weight`), quy trình chọn bộ tham số đồng thuận qua **`inner_cv_roc_auc`** cao nhất (không chạm outer Test fold).

### 5.1. Kết quả Nested 5-Fold Tuning Từng Mô hình (Tối ưu riêng từng Fold trên `25% dynamic_active`)

| Mô hình Tinh chỉnh (Per-Fold Inner CV) | $\bar{\tau}^*_k$ | Recall Mặc định ($\tau=0.50$) | Tuned Recall (`Mean ± SD`) | Tuned Precision | Tuned F1 (`Mean ± SD`) | ROC-AUC (`Mean ± SD`) | PR-AUC | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **CatBoost / HistGBM (Tuned)** | `0.426` | `0.7148` | `0.7776 ± 0.0076` | `0.6824` | **`0.7269 ± 0.0072`** | **`0.8489 ± 0.0040`** | `0.8281` | `0.1547` |
| **XGBoost (Tuned)** *(Calibrated)* | `0.352` | `0.6440` | `0.7667 ± 0.0122` | **`0.6859`** | `0.7240 ± 0.0060` | `0.8481 ± 0.0037` | **`0.8285`** | **`0.1511`** |
| **LightGBM (Tuned)** | `0.420` | `0.7117` | **`0.7794 ± 0.0192`** | `0.6790` | `0.7255 ± 0.0049` | `0.8475 ± 0.0034` | `0.8275` | `0.1549` |

**Chi tiết 5 Fold của `XGBoost (Tuned)` (`inner_cv_roc_auc`):**
- Fold 1: $\tau^*_1 = 0.36$, `inner_cv_roc_auc = 0.8462`, `Recall: 0.6219 -> 0.7493`, `F1 = 0.7214`, `AUC = 0.8489`, `Brier = 0.1522`.
- Fold 2: $\tau^*_2 = 0.36$, `inner_cv_roc_auc = 0.8481` *(cao nhất inner CV $\rightarrow$ Consensus params: `max_depth=5, learning_rate=0.03, n_estimators=220, subsample=0.8, colsample_bytree=0.75, reg_lambda=3.0, min_child_weight=1`)*, `Recall: 0.6542 -> 0.7587`, `F1 = 0.7187`, `AUC = 0.8422`, `Brier = 0.1529`.
- Fold 3: $\tau^*_3 = 0.35$, `inner_cv_roc_auc = 0.8468`, `Recall: 0.6446 -> 0.7721`, `F1 = 0.7188`, `AUC = 0.8488`, `Brier = 0.1513`.
- Fold 4: $\tau^*_4 = 0.34$, `inner_cv_roc_auc = 0.8442`, `Recall: 0.6524 -> 0.7762`, `F1 = 0.7297`, `AUC = 0.8524`, `Brier = 0.1481`.
- Fold 5: $\tau^*_5 = 0.35$, `inner_cv_roc_auc = 0.8476`, `Recall: 0.6470 -> 0.7773`, `F1 = 0.7312`, `AUC = 0.8484`, `Brier = 0.1510`.

> **Siêu tham số Đồng thuận (Consensus Params — chọn theo `inner_cv_roc_auc` cao nhất):**
> - **XGBoost (`scale_pos_weight=1.0`):** `{'subsample': 0.8, 'reg_lambda': 3.0, 'n_estimators': 220, 'min_child_weight': 1, 'max_depth': 5, 'learning_rate': 0.03, 'colsample_bytree': 0.75}`

---

## 6. Thí nghiệm Cảnh báo Sớm (Early Prediction: 25% $\rightarrow$ 50% $\rightarrow$ 75% $\rightarrow$ 100%)

Sử dụng bộ siêu tham số đồng thuận (Consensus Params) kết hợp tối ưu ngưỡng $\tau^*_k$ trong từng Fold cho cả 2 Cohort **`dynamic_active`** (sinh viên còn bám lớp tại mốc cắt) và **`full`** ($N = 32,593$):

### 6.1. Bảng Tiến hóa 5-Fold CV trên Cohort `dynamic_active`

| Mốc Tiến độ ($N$, At-Risk %) | Mô hình (Tuned + In-Fold $\tau^*_k$) | $\bar{\tau}^*_k \pm \text{SD}$ | Accuracy | Precision | Recall (`Mean ± SD`) | F1-Score (`Mean ± SD`) | ROC-AUC (`Mean ± SD`) | PR-AUC | OOF `(TN / FP / FN / TP)` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **25%** (`26,248`, `41.39%`) | `Ensemble / Stacking (Tuned)` | `0.324 ± 0.044` | `0.7541` | `0.6770` | **`0.7833 ± 0.0394`** | **`0.7250 ± 0.0051`** | **`0.8490 ± 0.0040`** | **`0.8291`** | `11,283 / 4,102 / 2,354 / 8,509` |
| **25%** (`26,248`, `41.39%`) | **`XGBoost (Tuned)`** *(`.pkl`)* | `0.344 ± 0.013` | **`0.7560`** | **`0.6803`** | `0.7750 ± 0.0161` | `0.7244 ± 0.0069` | `0.8485 ± 0.0043` | `0.8288` | `11,424 / 3,961 / 2,444 / 8,419` |
| **25%** (`26,248`, `41.39%`) | `CatBoost / HistGBM (Tuned)` | `0.422 ± 0.029` | `0.7543` | `0.6766` | `0.7814 ± 0.0252` | `0.7247 ± 0.0071` | `0.8484 ± 0.0036` | `0.8280` | `11,311 / 4,074 / 2,375 / 8,488` |
| **25%** (`26,248`, `41.39%`) | `LightGBM (Tuned)` | `0.418 ± 0.023` | `0.7537` | `0.6758` | `0.7796 ± 0.0217` | `0.7237 ± 0.0051` | `0.8478 ± 0.0036` | `0.8277` | `11,313 / 4,072 / 2,394 / 8,469` |
| **50%** (`24,601`, `37.46%`) | `CatBoost / HistGBM (Tuned)` | `0.516 ± 0.013` | **`0.8379`** | **`0.7911`** | `0.7716 ± 0.0074` | **`0.7811 ± 0.0039`** | **`0.9075 ± 0.0020`** | **`0.8862`** | `13,503 / 1,882 / 2,105 / 7,111` |
| **50%** (`24,601`, `37.46%`) | `Ensemble / Stacking (Tuned)` | `0.392 ± 0.048` | `0.8369` | `0.7881` | `0.7746 ± 0.0188` | `0.7808 ± 0.0048` | `0.9072 ± 0.0025` | `0.8861` | `13,451 / 1,934 / 2,077 / 7,139` |
| **50%** (`24,601`, `37.46%`) | `XGBoost (Tuned)` | `0.354 ± 0.018` | `0.8328` | `0.7704` | **`0.7894 ± 0.0094`** | `0.7796 ± 0.0054` | `0.9070 ± 0.0026` | `0.8861` | `13,212 / 2,173 / 1,941 / 7,275` |
| **50%** (`24,601`, `37.46%`) | `LightGBM (Tuned)` | `0.500 ± 0.035` | `0.8334` | `0.7787` | `0.7779 ± 0.0173` | `0.7778 ± 0.0060` | `0.9063 ± 0.0021` | `0.8852` | `13,334 / 2,051 / 2,047 / 7,169` |
| **75%** (`23,159`, `33.57%`) | `XGBoost (Tuned)` | `0.428 ± 0.072` | `0.8884` | `0.8666` | `0.7914 ± 0.0304` | `0.8264 ± 0.0069` | **`0.9460 ± 0.0018`** | **`0.9249`** | `14,422 / 963 / 1,622 / 6,152` |
| **75%** (`23,159`, `33.57%`) | `Ensemble / Stacking (Tuned)` | `0.472 ± 0.105` | **`0.8894`** | `0.8647` | `0.7973 ± 0.0275` | **`0.8288 ± 0.0091`** | `0.9456 ± 0.0017` | `0.9246` | `14,400 / 985 / 1,576 / 6,198` |
| **75%** (`23,159`, `33.57%`) | `CatBoost / HistGBM (Tuned)` | `0.566 ± 0.027` | `0.8862` | `0.8475` | **`0.8066 ± 0.0114`** | `0.8264 ± 0.0068` | `0.9456 ± 0.0020` | `0.9241` | `14,254 / 1,131 / 1,504 / 6,270` |
| **75%** (`23,159`, `33.57%`) | `LightGBM (Tuned)` | `0.600 ± 0.056` | `0.8886` | **`0.8675`** | `0.7899 ± 0.0268` | `0.8263 ± 0.0090` | `0.9453 ± 0.0022` | `0.9239` | `14,438 / 947 / 1,633 / 6,141` |
| **100%** (`22,522`, `31.69%`) | `XGBoost (Tuned)` | `0.402 ± 0.055` | `0.9173` | `0.8992` | **`0.8338 ± 0.0298`** | `0.8646 ± 0.0054` | **`0.9656 ± 0.0011`** | **`0.9487`** | `14,709 / 676 / 1,186 / 5,951` |
| **100%** (`22,522`, `31.69%`) | `LightGBM (Tuned)` | `0.644 ± 0.040` | **`0.9195`** | **`0.9238`** | `0.8131 ± 0.0151` | `0.8648 ± 0.0078` | `0.9653 ± 0.0013` | `0.9482` | `14,905 / 480 / 1,334 / 5,803` |
| **100%** (`22,522`, `31.69%`) | `Ensemble / Stacking (Tuned)` | `0.482 ± 0.073` | `0.9183` | `0.9041` | `0.8311 ± 0.0231` | **`0.8657 ± 0.0060`** | `0.9653 ± 0.0012` | `0.9484` | `14,750 / 635 / 1,205 / 5,932` |
| **100%** (`22,522`, `31.69%`) | `CatBoost / HistGBM (Tuned)` | `0.600 ± 0.046` | `0.9181` | `0.9042` | `0.8306 ± 0.0261` | `0.8653 ± 0.0045` | `0.9651 ± 0.0014` | `0.9480` | `14,749 / 636 / 1,209 / 5,928` |

*(Ghi chú: Brier Score của `XGBoost (Tuned)` qua 4 mốc giảm mạnh `0.1510 -> 0.1111 -> 0.0782 -> 0.0586`, đứng tốt nhất toàn bảng tại mọi mốc!)*

### 6.2. Đối chiếu trên `full` Cohort ($N = 32,593$, At-Risk Rate = `52.80%`)

Trên `full` cohort (bao gồm cả nhóm rút sớm trước mốc cắt), hiệu năng dự báo đạt mức rất cao:
- **Mốc 25%:** `LightGBM (Tuned)` đạt `AUC = 0.9022 ± 0.0013`, `F1 = 0.8253 ± 0.0020`, `Recall = 0.8221`; `XGBoost (Tuned)` đạt `AUC = 0.9019 ± 0.0011`, `Recall = 0.8149`, `F1 = 0.8247`; `CatBoost / HistGBM (Tuned)` đạt `AUC = 0.9020 ± 0.0012`, `Recall = 0.8190`, `F1 = 0.8240`.
- **Mốc 50%:** `AUC = 0.9491–0.9498`, `F1 = 0.8812–0.8821`, `Recall = 0.8508–0.8565`.
- **Mốc 75%:** `AUC = 0.9742–0.9744`, `F1 = 0.9207–0.9222`, `Recall = 0.8955–0.9020`.
- **Mốc 100%:** `AUC = 0.9844–0.9846`, `F1 = 0.9431–0.9439`, `Recall = 0.9128–0.9190`, `Accuracy = 0.9414–0.9427`, `PR-AUC = 0.9885–0.9887`.

![Tiến hóa Early Prediction 5-Fold qua 4 Mốc 25% -> 100%](figures/35_week7_early_prediction_5fold_progression_25_50_75_100.png)

### 6.3. Kiểm định Tổng quát hóa Temporal Out-of-Time (`2014J`) & Cross-Module (`LOMO`)

Để chứng minh năng lực triển khai thực tế khi dự đoán sang học kỳ tương lai và các học phần mới (không chỉ nội suy trong `5-Fold CV`):

1. **Temporal Out-of-Time (`2013B + 2013J + 2014B` $\rightarrow$ `2014J`, loại bỏ hoàn toàn sinh viên trùng từ tập Train để giữ `0` overlap):**
   - **Mốc 25%** ($N_{\text{train}} = 16,314$, $N_{\text{test}} = 8,753$, `At-Risk 37.66%` trên `2014J`, loại `1,181` SV học lại): tại ngưỡng lịch sử hiệu chuẩn $\tau_{\text{hist}} = 0.34$ (dùng `Historical SGKF InnerCV` với biên an toàn `0.80`), mô hình đạt **`ROC-AUC = 0.8218`**, **`PR-AUC = 0.7746`**, **`Brier = 0.1599`**, **`Recall = 0.7573`** (vượt mốc `0.75`, so với `0.6019` ở $\tau=0.50$), `Precision = 0.6148`, `F1 = 0.6786`, `Accuracy = 0.7299`.
   - **Mốc 50%** ($N_{\text{train}} = 15,507$, $N_{\text{test}} = 8,160$, `At-Risk 33.12%`, loại `934` SV): tại $\tau_{\text{hist}} = 0.31$, mô hình đạt **`ROC-AUC = 0.8807`**, **`PR-AUC = 0.8365`**, **`Brier = 0.1228`**, **`Recall = 0.8110`**, `F1 = 0.7110`, `Accuracy = 0.7816`.
2. **Leave-One-Module-Out (`LOMO` 25% Dynamic Active trên 7 học phần `AAA`–`GGG`):**
   - Trung bình qua 7 môn đạt **`ROC-AUC = 0.8220`**, **`Recall = 0.7773`**: `AAA` (`AUC 0.8012, Rec 0.9042`), `BBB` (`0.8043, 0.8027`), `CCC` (`0.8252, 0.9762`), `DDD` (`0.8531, 0.6630`), `EEE` (`0.8602, 0.4994`), `FFF` (`0.8482, 0.5988`), `GGG` (`0.7618, 0.9966`). Sự phân hóa Recall trên từng môn giữ nguyên một ngưỡng chung phản ánh chênh lệch `base_rate` và phân bố đặc trưng giữa các ngành STEM (`DDD/EEE/FFF`) và Khoa học Xã hội (`AAA/BBB`), khẳng định cần hiệu chuẩn ngưỡng theo phân nhóm môn khi mở rộng sang môn học mới hoàn toàn.

---

## 7. Thí nghiệm Mở rộng Phân loại Đa lớp 4-Class (`Distinction, Pass, Fail, Withdrawn`)

Bên cạnh bài toán nhị phân, mô hình được đánh giá trên 4 nhãn gốc của OULAD tại mốc sớm (`25% dynamic_active`) và cuối khóa (`100% dynamic_active`) sử dụng `sample_weight` cân bằng nghịch tần suất chuẩn (`compute_sample_weight('balanced')` cho cả LightGBM và XGBoost):

| Mốc (`dynamic_active`) | Mô hình 4-Class | Accuracy 4-Class | Macro-F1 4-Class | Weighted-F1 | OvR ROC-AUC | Collapsed Binary ROC-AUC | Collapsed Binary Recall ($\tau=0.50$) |
|---|---|---:|---:|---:|---:|---:|---:|
| **25%** | `LightGBM (4-Class)` | **`0.5177 ± 0.0065`** | **`0.4864 ± 0.0058`** | **`0.5251`** | **`0.7914`** | **`0.8473`** | **`0.7744`** |
| **25%** | `XGBoost (4-Class)` | `0.5095 ± 0.0061` | `0.4821 ± 0.0047` | `0.5177` | `0.7908` | `0.8455` | **`0.7744`** |
| **100%** | `LightGBM (4-Class)` | **`0.7844 ± 0.0109`** | **`0.6963 ± 0.0203`** | **`0.7918`** | **`0.9427`** | **`0.9650`** | **`0.8424`** |
| **100%** | `XGBoost (4-Class)` | `0.7692 ± 0.0087` | `0.6704 ± 0.0128` | `0.7796` | `0.9394` | `0.9640` | `0.8313` |

**Phát hiện Thực nghiệm Đa lớp:**
- Khi gộp xác suất $P(\text{At-Risk}) = P(\text{Fail}) + P(\text{Withdrawn})$, bộ phân loại 4 lớp đạt `Collapsed Binary ROC-AUC = 0.8473` (mốc 25%) và `0.9650` (mốc 100%) — tương đương hoàn toàn với mô hình nhị phân chuyên dụng (`0.8478–0.8490` và `0.9651–0.9656`).
- Trên Ma trận nhầm lẫn 4-Class OOF tại 25% của `LightGBM (4-Class)`, nhóm `Distinction` được nhận diện rất tốt (`2,167 / 3,024 = 71.7%`), trong khi thách thức lớn nhất nằm ở ranh giới giữa **`Fail`** và **`Withdrawn`** (`1,600` ca `Fail` bị dự đoán nhầm sang `Withdrawn` và `1,203` ca `Withdrawn` bị dự đoán nhầm sang `Fail`; `Withdrawn Recall OOF` đạt `0.3684`) — bởi cả hai nhóm này đều thể hiện hành vi suy giảm click và bỏ nộp bài rất giống nhau trong 1/4 học kỳ đầu.

![Tác động Nested Tuning và Ma trận Nhầm lẫn 4-Class OOF](figures/36_week7_hyperparameter_tuning_and_4class_analysis.png)

---

## 8. Đối chiếu Tiêu chí Hoàn thành (DoD) & Bàn giao Tuần 7

| Tiêu chí DoD / Deliverable | Ngưỡng Mục tiêu | Kết quả 5-Fold CV Đạt được | Trạng thái |
|---|---:|---:|:---:|
| **AUC-ROC Cảnh báo Sớm (25% Dynamic Active)** | `>= 0.80` | `0.8490 ± 0.0040` (`Stacking Tuned`) / `0.8485 ± 0.0043` (`XGBoost Tuned`) | **ĐẠT VƯỢT MỨC** |
| **Recall At-Risk (25% Dynamic Active)** | `>= 0.75` | `0.7833 ± 0.0394` (`Stacking Tuned`) / `0.7750 ± 0.0161` (`XGBoost Tuned`) | **ĐẠT** |
| **F1-Score (25% Dynamic Active)** | `>= 0.70` | `0.7250 ± 0.0051` (`Stacking Tuned`) / `0.7244 ± 0.0069` (`XGBoost Tuned`) | **ĐẠT** |
| **Early Prediction mốc 50% (Recall)** | `>= 0.65` | `0.7716–0.7894` (5-Fold Dynamic) / `0.8508–0.8565` (Full) | **ĐẠT VƯỢT MỨC (+13%)** |
| **Kiểm định Temporal OOT (`2014J`) & `LOMO`** | `AUC >= 0.80` | OOT `2014J`: `AUC 0.8218, Rec 0.7573` (25%); LOMO mean `AUC 0.8220` | **ĐẠT** |
| **5 Baseline Models + OOF Error Analysis** | 5 Fold, 0 Overlap | Hoàn tất `05_baseline_models.ipynb` (**8/8 Tests PASSED**, `13.908s`) | **HOÀN THÀNH** |
| **5 Advanced Models + Tuning + Statistical Test** | Paired $t$-test & McNemar | Hoàn tất `06_advanced_models.ipynb` (**12/12 Tests PASSED**, `1.141s`, đủ 4 mốc `25%–100%`) | **HOÀN THÀNH** |
| **Lưu trữ Mô hình Tái sử dụng cho Tuần 8 & Tuần 9** | `.pkl` + `.joblib` + `.json` | `best_model.pkl`, `best_model_5fold_ensemble.joblib`, `best_model_5fold_4milestones.joblib`, `best_model_metadata.json` | **HOÀN THÀNH** |
| **Tuân thủ `AGENTS.md` (No `src/`, No metrics in `reports/`)** | 100% Self-Contained | 0 file trong `src/`, toàn bộ metrics chỉ nằm tại `data/processed/` & `models/` | **ĐẠT 100%** |

**Định hướng Tuần 8 (SHAP / XAI & Error Analysis Chuyên sâu):**
- Sử dụng trực tiếp [`models/best_model.pkl`](file:///c:/Users/mrore/Project_I/models/best_model.pkl) (mô hình cây đơn `XGBoost (Tuned)` có tốc độ cao và tương thích TreeExplainer/Permutation) cùng [`models/best_model_5fold_ensemble.joblib`](file:///c:/Users/mrore/Project_I/models/best_model_5fold_ensemble.joblib) để rút trích **Top 10 Features**, phân tích **SHAP / Permutation Global & Local Explanations** cho 4 ca điển hình (`TP, FP, TN, FN`), kiểm định công bằng **Fairness** (theo vùng miền `region`, điều kiện kinh tế `imd_band`, giới tính `gender`, khuyết tật `disability`) và phân tích sai số sâu cho bài toán khóa luận. *(Lưu ý kỹ thuật cho Tuần 8: thư viện `shap` trên máy Windows hiện gặp cảnh báo DLL Windows Application Control khi nạp `shap._cutils`, cần kiểm tra nâng cấp/cấu hình thay thế bằng XGBoost native `pred_contribs=True` (Exact TreeSHAP built-in!) + `sklearn.inspection.permutation_importance` để đảm bảo kết quả SHAP chính xác 100% mà không phụ thuộc C-extension `shap`.)*

# Hệ thống Phân tích Dữ liệu Học tập LMS & Cảnh báo Sớm Sinh viên (OULAD × SEDL)

> **Đồ án Project I — Đại học Bách khoa Hà Nội (HUST)**  
> **Sinh viên thực hiện:** Vũ Hoà Bình (MSSV: `202416137`)  
> **Phạm vi:** Khám phá dữ liệu đa chiều (EDA), Tiền xử lý chống rò rỉ, Trích xuất đặc trưng theo khung **Adapted 3D-SEDL + Context**, Huấn luyện & Đối chuẩn 10 mô hình Học máy **5-Fold Stratified Group CV**, Giải thích mô hình (**Explainable AI — Exact TreeSHAP, Joint OHE Permutation Importance, XGBoost Gain**) qua **4 mốc thời gian (`25%, 50%, 75%, 100%`)** và Xây dựng **Ứng dụng Demo Cảnh báo Sớm Streamlit**.

---

## 1. Tổng quan Đề tài & Câu hỏi Nghiên cứu

Trong các hệ thống quản lý học tập trực tuyến (LMS), tỷ lệ sinh viên bỏ học (*Withdrawn*) hoặc không đạt (*Fail*) thường rất cao ngay từ nửa đầu khóa học. Đề tài này xây dựng một quy trình Khoa học Dữ liệu & Học máy hoàn chỉnh trên bộ dữ liệu mở **Open University Learning Analytics Dataset (OULAD)** [Kuzilek et al., 2017] kết hợp khung lý thuyết **Student Engagement in Digital Learning (SEDL)** [Bergdahl et al., 2024] để giải quyết 3 câu hỏi nghiên cứu:

1. **RQ1:** Các chỉ số tương tác nào trên LMS (lượt click theo loại tài nguyên, nhịp độ học tập, tiến độ nộp bài, điểm số sớm) có mối liên hệ mạnh nhất với kết quả học tập cuối kỳ?
2. **RQ2:** Có thể dự đoán chính xác sinh viên có nguy cơ gặp khó khăn (*At-Risk = Fail + Withdrawn*) ngay từ giai đoạn sớm (`25%` và `50%` thời lượng khóa học) mà vẫn đạt độ nhạy mục tiêu $\text{Recall} \ge 0.75$ hay không?
3. **RQ3:** Những đặc trưng và chiều tương tác nào (Behavioural, Cognitive, Demographic & Context, Social) đóng vai trò quyết định đối với dự báo rủi ro qua các mốc thời gian, và mô hình giải thích được cả ở mức toàn cục lẫn từng cá nhân như thế nào?

---

## 2. Cơ sở Lý thuyết & Dữ liệu

### 2.1. Bộ dữ liệu OULAD
- **Nguồn:** Open University Learning Analytics Dataset (The Open University, UK).
- **Quy mô:** **32,593** lượt đăng ký học phần (`28,785` sinh viên duy nhất) qua **7 học phần** (`AAA`–`GGG`) và **4 học kỳ** (`2013B`, `2013J`, `2014B`, `2014J`), bao gồm 7 bảng chuẩn (`courses`, `assessments`, `studentInfo`, `studentRegistration`, `studentAssessment`, `studentVle`, `vle`).
- **Biến mục tiêu nhị phân (`at_risk`):**
  - `1` (**At-Risk**): `Fail` + `Withdrawn` (`52.80%` trên toàn bộ `32,593` lượt đăng ký).
  - `0` (**Not At-Risk / Safe**): `Pass` + `Distinction` (`47.20%`).
- **Chống rò rỉ dữ liệu theo thời gian (`Dynamic Active Cohort`):** Tại mỗi lát cắt $T \in \{25\%, 50\%, 75\%, 100\%\}$ thời lượng môn học, quy trình chỉ giữ lại dữ liệu tương tác phát sinh đến ngày $T_{\text{cutoff}}$ và lọc các sinh viên chưa hủy đăng ký trước mốc cắt (`date_unregistration.isna() | date_unregistration > cutoff_day`). Quy mô `dynamic_active` qua 4 mốc lần lượt là **$N = 26,248$** (`25%`), **$N = 24,601$** (`50%`), **$N = 23,159$** (`75%`) và **$N = 22,522$** (`100%`).

### 2.2. Khung Tương tác Đa chiều Adapted 3D-SEDL + Context
Khung **SEDL (Student Engagement in Digital Learning)** gốc của Bergdahl et al. (2024) gồm 4 chiều: *Behavioural*, *Cognitive*, *Emotional* và *Social*. Do nhật ký clickstream và điểm số trong OULAD không ghi nhận trực tiếp trạng thái cảm xúc chủ quan (*enjoyment, frustration, anxiety* — chiều *Emotional* theo Bergdahl et al., 2024, tr. 24), nghiên cứu vận hành hóa cấu trúc **Adapted 3D-SEDL + Context** gồm **94 biến gốc** đưa vào mô hình (**114 cột** sau mã hóa One-Hot và gắn cờ thiếu dữ liệu; phân biệt với **92 biến** liệt kê trong `feature_catalog_week6.csv` chưa tính `code_module` và 3 cờ thiếu dữ liệu tạo *in-fold*) trên 3 chiều tương tác quan sát được kết hợp nhóm biến bối cảnh nhân khẩu học:
- **Behavioural (Hành vi):** Tổng lượt click, số ngày hoạt động, tỷ lệ hoàn thành bài tập (`submission_rate`, `course_progress_submission_rate`), thời gian vắng mặt gần nhất (`days_since_last_activity`, `max_inactivity_streak`), tính đều đặn hàng tuần (`consistency_score`, `login_regularity` — chỉ số ổn định tần suất click ngày), hệ số suy giảm tương tác (`engagement_decay`).
- **Cognitive (Nhận thức & Học thuật):** Tương tác học liệu lõi (`oucontent`, `quiz`, `resource`), độ đa dạng và Entropy tài nguyên (`activity_diversity`, `activity_entropy`), điểm trung bình có trọng số (`weighted_avg_score`, `avg_score`), quỹ đạo điểm số (`score_trend_slope`).
- **Social (Xã hội):** Tương tác diễn đàn thảo luận (`clicks_forumng`, `forumng_ratio`), wiki và phòng học trực tuyến (`clicks_ouwiki`, `clicks_oucollaborate`).
- **Demographic & Context (Nhân khẩu học & Bối cảnh Tĩnh):** Học vấn đầu vào (`highest_education`), chỉ số kinh tế-xã hội vùng (`imd_band`), độ tuổi (`age_band`), tín chỉ (`studied_credits`), số lần học lại (`num_of_prev_attempts`) và học phần (`code_module`).

---

## 3. Cấu trúc Dự án (Kiến trúc Notebook-Only)

Dự án tuân thủ nghiêm ngặt kiến trúc **Notebook-Only** (tự chủ 100% trong `notebooks/`, không sử dụng thư mục `src/`):

```text
Project_I/
├── 01_Bao_cao_tong_hop/                   # Báo cáo tổng hợp & Slide thuyết trình cuối kỳ
├── 02_Bao_cao_qua_trinh/                  # Báo cáo học thuật LaTeX & PDF từng tuần (W1–W8)
│   └── Cac_tai_lieu_khac/                 # Kế hoạch dự án & các báo cáo Markdown chi tiết theo tuần
├── 03_Code/
│   ├── Source_Code/                       # Mã nguồn thực nghiệm chuẩn Notebook-Only
│   │   ├── README.md                      # Tài liệu hướng dẫn tổng quan (tệp này)
│   │   ├── requirements.txt               # Danh sách thư viện Python tái lập môi trường
│   │   ├── notebooks/                     # Chuỗi 7 Jupyter Notebooks tự chủ hoàn toàn
│   │   │   ├── 01_data_loading.ipynb      # Tuần 1-2: Tải, kiểm tra tính toàn vẹn 7 bảng OULAD
│   │   │   ├── 02_eda.ipynb               # Tuần 3: EDA đa chiều, kiểm định thống kê & SEDL
│   │   │   ├── 03_preprocessing.ipynb     # Tuần 4: Imputation, IQR capping, Log1p, RobustScaler, SMOTE
│   │   │   ├── 04_feature_engineering.ipynb # Tuần 5-6: Tạo 4 lát cắt 25/50/75/100% & bộ đặc trưng Adapted 3D-SEDL
│   │   │   ├── 05_baseline_models.ipynb   # Tuần 7A: 5-Fold Stratified Group CV cho 5 Baseline
│   │   │   ├── 06_advanced_models.ipynb   # Tuần 7B: 5-Fold CV + Nested Tuning + 10 mô hình đa mốc
│   │   │   └── 07_model_explanation.ipynb # Tuần 8A: XAI đa mốc 25%–100% (Gain, Joint OHE Perm, Exact TreeSHAP)
│   │   ├── models/
│   │   │   ├── best_model.pkl             # Mô hình XGBoost (Tuned) đồng thuận tại 25% dynamic_active
│   │   │   ├── best_model_5fold_ensemble.joblib   # Bộ 5 mô hình + tiền xử lý In-Fold mốc 25%
│   │   │   ├── best_model_5fold_4milestones.joblib# Bộ 5-Fold OOF + tiền xử lý In-Fold + ngưỡng tau*_k cho cả 4 mốc 25%–100%
│   │   │   └── best_model_metadata.json   # Danh sách 114 đặc trưng, siêu tham số & metrics CV
│   │   ├── data/
│   │   │   ├── raw/                       # Dữ liệu OULAD gốc (7 tệp CSV)
│   │   │   └── processed/                 # Dữ liệu & kết quả thực nghiệm phân theo từng tuần
│   │   │       ├── week3_eda/
│   │   │       ├── week4_preprocessing/
│   │   │       ├── week5_6_snapshots/     # 4 tệp lát cắt 25%, 50%, 75%, 100%
│   │   │       ├── week5_feature_engineering/
│   │   │       ├── week6_advanced_features/
│   │   │       ├── week7_modeling/
│   │   │       └── week8_xai/             # Metrics XAI, Top Consensus, Case Studies & OOF summary 4 mốc
│   │   └── reports/
│   │       └── figures/                   # 50 tệp hình vẽ phân tích PNG (01..41, 45..48, 51..53)
│   └── Web_Demo/
│       ├── README.md                      # Tài liệu hướng dẫn chi tiết cho Web Demo Streamlit
│       ├── app.py                         # Ứng dụng Streamlit Cảnh báo Sớm & XAI 5-Fold OOF Đa mốc (3 Tab)
│       └── start.bat                      # Script khởi chạy nhanh Streamlit trên Windows
└── 04_Tai_lieu_minh_chung/
    ├── Screenshots/                       # Ảnh chụp giao diện Demo thực tế (6 PNG)
    ├── Video_Demo/                        # Thư mục lưu video demo hệ thống
    └── Tai_lieu_tham_khao/                # Tài liệu tham khảo khoa học
```

---

## 4. Tóm tắt Kết quả Chính (Tuần 3 – Tuần 8)

### 4.1. Thẩm định 5-Fold Stratified Group OOF qua 4 Mốc (`XGBoost (Tuned)`, Calibrated Dynamic Active)
Nhờ khóa chặt `id_student` qua `StratifiedGroupKFold(n_splits=5)`, tiền xử lý **100% In-Fold (Zero Data Leakage)** và giữ phân phối xác suất hiệu chuẩn (`scale_pos_weight=1.0`, tinh chỉnh ngưỡng In-Fold $\tau^*_k$):

| Mốc | Quy mô ($N$) | Ngưỡng $\bar{\tau}^*$ | ROC-AUC | PR-AUC | Recall | Precision | F1-Score | Brier | Max SHAP Err |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **25%** | 26,248 | 0.344 | **0.8485** | 0.8288 | **0.7750** | 0.6803 | 0.7244 | 0.1510 | `3.68e-07` |
| **50%** | 24,601 | 0.354 | **0.9071** | 0.8861 | **0.7894** | 0.7704 | 0.7796 | 0.1111 | `3.16e-07` |
| **75%** | 23,159 | 0.428 | **0.9460** | 0.9249 | **0.7914** | 0.8666 | 0.8263 | 0.0782 | `3.08e-07` |
| **100%** | 22,522 | 0.402 | **0.9656** | 0.9487 | **0.8338** | 0.8992 | 0.8646 | 0.0586 | `3.91e-07` |

- **Kiểm định Tổng quát hóa Temporal & Cross-Module (Tuần 7B):** Ngoài 5-Fold CV, hệ thống vượt kiểm định **Out-of-Time** trên kỳ tương lai `2014J` (`25%`: $\text{ROC-AUC} = 0.8190$, $\text{Recall} = 0.7679$, $\text{F1} = 0.6772$ tại $\tau_{\text{hist}} = 0.33$; `50%`: $\text{ROC-AUC} = 0.8816$, $\text{Recall} = 0.8039$, $\text{F1} = 0.7120$ tại $\tau_{\text{hist}} = 0.32$) và **Leave-One-Module-Out (LOMO)** trên cả 7 học phần (`AAA`–`GGG`, `mean ROC-AUC = 0.8201`, `mean Recall = 0.7818`, `mean F1 = 0.6327`).

### 4.2. Giải thích Mô hình Đa mốc (XAI) & Ứng dụng Demo (`Tuần 8`)
- Triển khai 3 kỹ thuật XAI bổ trợ qua cả **4 mốc (`25%, 50%, 75%, 100%`)**: **XGBoost Gain**, **5-Fold OOF Permutation Importance** (gồm **Parent-Grouped Permutation** chống lạm phát OHE), và **Exact TreeSHAP** (`pred_contribs=True` kết hợp **Grouped OHE SHAP** và nội suy ngưỡng đảo dấu $\phi = 0$).
- Theo khung **Adapted SEDL + Context** (cấp parent feature sau gộp OHE), tỷ trọng nhóm đặc trưng dịch chuyển rõ nét theo tiến độ khóa học: `Behavioural` tăng từ `42.06%` (`25%`) lên `62.79%` (`100%`), `Cognitive` đạt `38.75%` $\rightarrow$ `30.65%`, `Social` đạt `1.09%` $\rightarrow$ `1.11%`, trong khi `Demographic & Context` giảm mạnh từ `18.10%` xuống còn `5.45%`.
- Xây dựng ứng dụng **Streamlit Dashboard (`03_Code/Web_Demo/app.py`)** chấm điểm **5-Fold Out-of-Fold chuẩn cho cả 4 mốc (`25%–100%`)** trên cả `Dynamic Active` và `Full Cohort`, gồm **3 Tab chuyên sâu**:
  1. **Tổng quan & XAI:** 5 thẻ KPI theo mốc, phân tầng 4 mức rủi ro co giãn đơn điệu theo $\tau$, breakdown theo `code_module` và `code_presentation`, ma trận nhầm lẫn và bảng **Top 10 Grouped OHE Consensus XAI** + tương quan hạng Spearman theo từng mốc.
  2. **Ưu tiên Can thiệp & Cold-Start CSV Upload:** Bảng tra cứu sinh viên `At-Risk` sắp xếp theo `Risk Score`, tìm kiếm theo `id_student`, lọc đa tiêu chí, xuất file `.csv`, và **nhập tệp `.csv` danh sách sinh viên mới (Cold-Start Upload)** chấm điểm tức thời bằng **5-Fold OOF Ensemble** + Top-3 Exact TreeSHAP.
  3. **Hồ sơ Sinh viên theo ID (Tra cứu Toàn cục 360°):** Tra cứu độc lập bộ lọc Sidebar trên toàn bộ `32,593` lượt đăng ký / `28,785` sinh viên (`Full Cohort` 5-Fold OOF 0% rò rỉ), gồm hồ sơ nhân khẩu học, **quỹ đạo rủi ro OOF 4 mốc (`25% → 100%`)**, biểu đồ **Exact TreeSHAP Top 15 (Parent-Grouped OHE)**, **Radar 4 chiều Adapted SEDL + SRL**, lịch sử bài đánh giá, chuỗi tương tác VLE 20 loại và xuất trọn bộ JSON/CSV.

---

## 5. Hướng dẫn Cài đặt & Vận hành

### 5.1. Yêu cầu Môi trường
- Python **3.10+** (đã kiểm chứng trên **Python 3.12.10**, Windows).
- Cài đặt toàn bộ thư viện cần thiết:

```bash
pip install -r requirements.txt
```

### 5.2. Tái tạo Pipeline Notebook (Tùy chọn)
Nếu muốn chạy lại toàn bộ quy trình từ dữ liệu gốc OULAD (`data/raw/`), thực thi tuần tự các notebook trong `notebooks/`:
1. `01_data_loading.ipynb`
2. `02_eda.ipynb`
3. `03_preprocessing.ipynb`
4. `04_feature_engineering.ipynb`
5. `05_baseline_models.ipynb`
6. `06_advanced_models.ipynb`
7. `07_model_explanation.ipynb`

### 5.3. Truy cập & Khởi chạy Ứng dụng Demo Streamlit
- **Phiên bản triển khai trực tuyến (Live Demo):** **[https://lms-early-warning-xai.streamlit.app/](https://lms-early-warning-xai.streamlit.app/)**

Để chạy cục bộ từ thư mục mã nguồn (`03_Code/Source_Code/`), chạy lệnh sau:

```bash
streamlit run ../Web_Demo/app.py
```

Hoặc từ thư mục gốc của dự án (`Project_I/`):

```bash
streamlit run 03_Code/Web_Demo/app.py
```

(Trên Windows, có thể chạy trực tiếp tệp `03_Code/Web_Demo/start.bat`.)

Sau đó mở trình duyệt tại địa chỉ mặc định `http://localhost:8501`.

---

## 6. Tài liệu Tham khảo Chính
- Bergdahl, N., Bond, M., Sjöberg, J., Dougherty, M., & Oxley, E. (2024). *Unpacking student engagement in higher education learning analytics: a systematic review*. International Journal of Educational Technology in Higher Education, 21(1), 63. https://doi.org/10.1186/s41239-024-00493-y
- Chen, T., & Guestrin, C. (2016). *XGBoost: A scalable tree boosting system*. Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, 785–794.
- Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2017). *Open university learning analytics dataset*. Scientific Data, 4, 170171.
- Lundberg, S. M., Erion, G., Chen, H., DeGrave, A., Prutkin, J. M., Nair, B., ... & Lee, S. I. (2020). *From local explanations to global understanding with explainable AI for trees*. Nature Machine Intelligence, 2(1), 56–67.

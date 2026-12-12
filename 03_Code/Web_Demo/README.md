# Web Demo — Hệ thống Cảnh báo Sớm Sinh viên & Giải thích XAI Đa mốc (OULAD × SEDL)

> **Đồ án Project I — Đại học Bách khoa Hà Nội (HUST)**  
> **Sinh viên thực hiện:** Vũ Hoà Bình (MSSV: `202416137`)  
> **🌐 Web Demo Trực tuyến (Deploy):** **[https://lms-early-warning-xai.streamlit.app/](https://lms-early-warning-xai.streamlit.app/)**  
> **Giao diện Web (Local):** Streamlit Dashboard chạy trên `localhost` (cổng mặc định `8501`)

---

## 1. Giới thiệu & Kiến trúc Suy luận

Ứng dụng Web Demo (`app.py`) cung cấp giao diện trực quan phục vụ giảng viên và cố vấn học tập theo dõi nguy cơ bỏ học / không đạt (`at_risk = Fail + Withdrawn`) của sinh viên qua **4 mốc thời lượng khóa học (`25%`, `50%`, `75%`, `100%`)**.

### Kiến trúc suy luận cốt lõi
- **Động cơ tiền xử lý In-Fold (`OULAD5FoldCVEngine`):** Bảo toàn quy trình biến đổi **114 đặc trưng** (Imputation theo fold, chặn ngoại lai IQR, `log1p`, `RobustScaler`, One-Hot Encoding cho `gender`, `disability`, `region`, `code_module` và 3 cờ thiếu dữ liệu `imd_was_missing`, `has_no_submissions`, `has_no_clicks`), đồng bộ với chuỗi notebook thực nghiệm (`05`–`07`) với nguyên tắc **Zero Data Leakage**.
- **Chấm điểm 5-Fold Stratified Group OOF (`id_student`):** Mỗi sinh viên trong tập dữ liệu được dự báo bằng đúng mô hình và bộ tiền xử lý của fold giữ ngoài (*Out-of-Fold*) tương ứng; ưu tiên đối chiếu phân hoạch từ `demo_oof_{pct}pct_summary.csv` và dự phòng bằng `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`.
- **Dự báo lô sinh viên mới (*Cold-Start Batch*):** Sử dụng tổ hợp xác suất trung bình 5 fold XGBoost (Tuned) và trung bình giá trị **Exact TreeSHAP** (`pred_contribs=True`) của 5 fold, kết hợp sinh khuyến nghị can thiệp sư phạm thích ứng theo từng mốc.
- **Nạp mô hình linh hoạt:** Ưu tiên nạp gói đa mốc `best_model_5fold_4milestones.joblib`; nếu chưa có, hệ thống tự động fallback về gói mốc `25%` (`best_model_5fold_ensemble.joblib` và `best_model.pkl`).

---

## 2. Cấu trúc Thư mục `Web_Demo/` và Tài nguyên Phụ thuộc

### 2.1. Bên trong `03_Code/Web_Demo/`
```text
03_Code/Web_Demo/
├── app.py       # Mã nguồn ứng dụng Streamlit (3 Tab, Sidebar điều khiển, Cold-Start Scoring)
├── start.bat    # Script khởi chạy nhanh trên Windows (tự kiểm tra Python, port 8501, mở trình duyệt)
└── README.md    # Tài liệu hướng dẫn cài đặt, chạy localhost và sử dụng (tệp này)
```

### 2.2. Các thư mục & tệp phụ thuộc từ `../Source_Code/`
`app.py` tự động tham chiếu tương đối tới `03_Code/Source_Code/` qua các đường dẫn sau:

| Biến trong `app.py` | Đường dẫn tương đối từ `Web_Demo/` | Thành phần bắt buộc / tùy chọn |
| --- | --- | --- |
| `MODELS_DIR` | `../Source_Code/models/` | **Bắt buộc:** `best_model_5fold_4milestones.joblib` (hoặc cặp fallback `best_model_5fold_ensemble.joblib` + `best_model.pkl`) và `best_model_metadata.json` |
| `SNAPSHOTS_DIR` | `../Source_Code/data/processed/week5_6_snapshots/` | **Bắt buộc:** `features_snapshot_25pct.csv`, `features_snapshot_50pct.csv`, `features_snapshot_75pct.csv`, `features_snapshot_100pct.csv` |
| `WEEK6_DIR` | `../Source_Code/data/processed/week6_advanced_features/` | **Bắt buộc:** `feature_catalog_week6.csv` |
| `RAW_DIR` | `../Source_Code/data/raw/` | **Bắt buộc cho Tab 3 (Tra cứu 360°):** `studentInfo.csv`, `studentRegistration.csv`, `courses.csv`, `assessments.csv`, `studentAssessment.csv`, `vle.csv`, `studentVle.csv` (hoặc `studentVle.parquet` nếu có) |
| `WEEK8_XAI_DIR` | `../Source_Code/data/processed/week8_xai/` | **Tùy chọn (khuyến nghị có):** `week8_xai_metrics.json`, `top_features_grouped_consensus_4milestones_week8.csv`, `top_features_consensus_4milestones_week8.csv`, `demo_oof_{25,50,75,100}pct_summary.csv`, `case_studies_week8.json` |

---

## 3. Yêu cầu Hệ thống & Cài đặt Thư viện

- **Hệ điều hành:** Windows 10/11 (khuyến nghị nếu dùng `start.bat`), hoặc Linux/macOS khi chạy qua `streamlit run`.
- **Python:** Phiên bản **3.10 trở lên** (đã kiểm chứng trên **Python 3.12.10**).
- **Cổng mạng nội bộ:** `8501` (mặc định của Streamlit).

### Cài đặt thư viện phụ thuộc
Mở terminal tại thư mục `03_Code/Web_Demo/` và chạy:

```bash
pip install -r ../Source_Code/requirements.txt
```

Hoặc từ thư mục gốc dự án (`Project_I/`):

```bash
pip install -r 03_Code/Source_Code/requirements.txt
```

Các thư viện chính phục vụ Web Demo gồm: `streamlit>=1.50.0`, `pandas`, `numpy`, `scipy`, `scikit-learn`, `xgboost`, `joblib`, `plotly`, `pyarrow`.

---

## 4. Truy cập Trực tuyến & Hướng dẫn Khởi chạy trên `localhost`

### 🌐 Truy cập nhanh bản Demo đã triển khai (Streamlit Community Cloud)
Giảng viên và người dùng có thể trải nghiệm trực tiếp toàn bộ 3 Tab của hệ thống mà không cần cài đặt môi trường qua đường dẫn:

- **URL Demo Trực tuyến:** **[https://lms-early-warning-xai.streamlit.app/](https://lms-early-warning-xai.streamlit.app/)**

---

### Cách 1: Khởi chạy nhanh bằng `start.bat` (Windows)
1. Mở thư mục `03_Code/Web_Demo/` và nhấp đúp tệp **`start.bat`** (hoặc chạy `start.bat` trong Command Prompt / PowerShell).
2. Script sẽ tự động:
   - Kiểm tra sự tồn tại của `app.py` và lệnh `python` trong `PATH`.
   - Kiểm tra xem cổng `8501` đã có tiến trình lắng nghe hay chưa.
   - Khởi chạy máy chủ bằng lệnh:
     ```bat
     python -m streamlit run "app.py" --server.port 8501 --server.headless true
     ```
   - Chờ health-check tại `http://127.0.0.1:8501/_stcore/health` và tự động mở trình duyệt tại **`http://localhost:8501`**.
3. Để dừng server: đóng cửa sổ `"LMS Demo Server (Port 8501)"` hoặc nhấn `Ctrl + C` trong cửa sổ đó.

### Cách 2: Khởi chạy bằng dòng lệnh từ `03_Code/Web_Demo/`
```bash
cd 03_Code/Web_Demo
streamlit run app.py
```

### Cách 3: Khởi chạy bằng dòng lệnh từ thư mục gốc dự án (`Project_I/`)
```bash
streamlit run 03_Code/Web_Demo/app.py
```

### Cách 4: Khởi chạy từ `03_Code/Source_Code/`
```bash
cd 03_Code/Source_Code
streamlit run ../Web_Demo/app.py
```

Sau khi khởi chạy theo Cách 2–4, truy cập trình duyệt tại địa chỉ **`http://localhost:8501`**.

---

## 5. Mô tả Chi tiết Giao diện & 3 Tab Chức năng trong `app.py`

### Bộ lọc & Cấu hình Dự báo (Sidebar)
Thanh bên (`⚙️ Bộ lọc & Cấu hình Dự báo`) điều phối dữ liệu cho Tab 1 và Tab 2:
- **Mốc dự báo thời lượng khóa học (%):** Chọn `25`, `50`, `75` hoặc `100` (mặc định `25%`). Khi đổi mốc, ngưỡng `τ` tự động đồng bộ về ngưỡng tối ưu `mean_threshold` của mốc đó.
- **Tập hợp Sinh viên (Cohort):**
  - `dynamic_active` (*Dynamic Active — Khuyến nghị*): Chỉ giữ sinh viên đang theo học tại mốc cắt (`date_unregistration.isna() | date_unregistration > cutoff_day`).
  - `full` (*Full Cohort*): Toàn bộ lượt đăng ký OULAD (`32,593` lượt).
- **Học phần (`code_module`) & Kỳ học (`code_presentation`):** Lọc theo từng môn (`AAA`–`GGG`), từng kỳ (`2013B`, `2013J`, `2014B`, `2014J`) hoặc `Tất cả`.
- **Ngưỡng quyết định cảnh báo (`τ`):** Thanh trượt trong khoảng `0.100` – `0.900` (bước `0.001`). Khi giữ ở giá trị mặc định của mốc, hệ thống áp dụng chính xác ngưỡng từng fold `τ*_k` (`oof_fold_tau`); khi kéo tùy chỉnh, hệ thống hiển thị nút `↺ Đặt lại τ* tối ưu`.

---

### Tab 1 — `📊 1. Tổng quan & XAI`
Cung cấp cái nhìn tổng thể về hiệu năng mô hình và phân bố rủi ro trên cohort đang lọc:
- **5 thẻ KPI theo mốc:** Quy mô Cohort & số sinh viên duy nhất; Số SV Cảnh báo (`Risk ≥ τ`) & tỷ lệ thực tế `at_risk`; Độ nhạy (`Recall`) kèm tham chiếu 5-Fold CV; `Precision / F1-Score` cùng `Accuracy` & `Brier Score`; `ROC-AUC / PR-AUC` kèm `Max TreeSHAP Additivity Error`. *(Khi chọn `Full Cohort`, hệ thống cảnh báo riêng số lượt rút môn trước mốc cắt và chỉ tính metric đánh giá trên tập `is_active_at_cutoff` hợp lệ.)*
- **Phân tầng 4 mức rủi ro:** Biểu đồ Donut và bảng thống kê 4 tầng co giãn đơn điệu theo ngưỡng `τ`:
  - `Nguy cơ Rất cao`: `prob >= τ + 0.50 * (1 - τ)`
  - `Nguy cơ Cao`: `τ <= prob < τ + 0.50 * (1 - τ)`
  - `Theo dõi`: `0.65 * τ <= prob < τ`
  - `Rủi ro thấp`: `prob < 0.65 * τ`
- **Phân tích theo Học phần & Kỳ học + Ma trận nhầm lẫn:** Biểu đồ cột nhóm so sánh tỷ lệ *Dự báo Cảnh báo* vs *Thực tế At-Risk* theo `code_module`, bảng phân bố theo `code_presentation` và Ma trận nhầm lẫn (*Confusion Matrix*) của cohort đang lọc.
- **Top 10 Đặc trưng Đồng thuận Toàn cục (`Grouped OHE Consensus XAI`):** Hiển thị biểu đồ ngang theo 4 chiều *Adapted SEDL + Context* và bảng điểm đồng thuận gộp biến gốc `0.45 × SHAP + 0.35 × Permutation + 0.20 × Gain` kèm hệ số tương quan hạng Spearman (`SHAP vs Perm`, `SHAP vs Gain`, `Perm vs Gain`) theo từng mốc.

---

### Tab 2 — `🚨 2. Ưu tiên Can thiệp` (Danh sách ưu tiên & Cold-Start CSV Upload)
Hỗ trợ cố vấn học tập lọc danh sách sinh viên cần can thiệp và chấm điểm lô sinh viên mới:
- **Bộ lọc Triage & Xuất danh sách:** Tìm kiếm theo `id_student`, lọc đa chọn theo `Mức độ Rủi ro`, tùy chọn `Chỉ hiện Risk ≥ τ`, chọn số dòng hiển thị (`50`, `100`, `250`, `500`), bảng dữ liệu tô màu theo `risk_score` và nút **`⬇️ Tải danh sách CSV`** (`canh_bao_som_{pct}pct_{module}.csv`).
- **Dự báo Lô Sinh viên Mới (`📤 Dự báo Lô Sinh viên Mới (CSV Upload - Cold Start)`):**
  - Cho phép tải tệp mẫu **`template_cold_start_{pct}pct.csv`** (5 dòng đầu từ cohort hiện tại, đã loại bỏ cột nhãn/điểm dự báo).
  - Tải lên tệp `.csv` chứa sinh viên mới, chấm điểm tức thời bằng **5-Fold XGBoost Ensemble** + trung bình **Exact TreeSHAP** 5 fold, trả về `risk_score`, `pred_at_risk`, `risk_tier`, `top1_driver`..`top3_driver`, `top1_shap`..`top3_shap` và `recommended_action`, đồng thời cho phép tải kết quả **`ket_qua_cold_start_{pct}pct.csv`**.

#### Bảng các cột đầu vào hỗ trợ cho Cold-Start CSV Upload
> **Điều kiện tối thiểu bắt buộc:** Tệp CSV tải lên phải có **ít nhất 1 trong 5 cột tín hiệu cốt lõi**: `total_clicks`, `active_days`, `submission_rate`, `avg_score`, `weighted_avg_score`. Các cột còn lại nếu thiếu sẽ được điền mặc định (`0.0`, `NaN` đối với điểm/ngày nộp sớm/biến ordinal, hoặc `"Missing"` đối với biến phân loại) và hệ thống sẽ cảnh báo số cột bị thiếu.

| Nhóm cột | Các cột hỗ trợ trong CSV | Ghi chú xử lý trong `score_cold_start_batch` |
| --- | --- | --- |
| **Định danh & ngữ cảnh (khuyến nghị)** | `id_student`, `code_module`, `code_presentation` | Nếu thiếu `id_student`, tự sinh `NEW_0001`, `NEW_0002`, ...; `code_module` thiếu được gán `"Missing"`. |
| **Nhân khẩu học & đăng ký** | `gender`, `disability`, `region`, `highest_education`, `imd_band`, `age_band`, `date_registration`, `num_of_prev_attempts`, `studied_credits`, `module_presentation_length`, `days_before_start`, `is_repeat_student`, `credit_overload`, `is_late_registration` | Mã hóa theo `ORDINAL_MAPPINGS` và One-Hot Encoding theo trạng thái từng fold; `imd_band`, `date_registration` thiếu được impute theo thống kê fold. |
| **Hành vi & nhịp độ học tập** | `total_clicks`, `active_days`, `clicks_per_day`, `clicks_per_active_day`, `click_std`, `click_cv`, `active_days_in_course`, `active_days_ratio`, `pre_course_clicks`, `has_pre_course_clicks`, `active_span_days`, `clicks_week_1_to_4`, `clicks_last_2_weeks`, `clicks_trend`, `engagement_decay`, `days_since_last_activity`, `inactivity_ratio`, `max_inactivity_streak`, `consistency_score`, `active_weeks`, `login_regularity`, `weekend_clicks`, `weekend_ratio`, `burst_count`, `burst_ratio` | Khuyến nghị cung cấp đầy đủ để phản ánh đúng quỹ đạo gắn kết; cột thiếu điền `0.0`. |
| **20 loại tài nguyên VLE & tỷ trọng** | `clicks_dataplus`, `clicks_dualpane`, `clicks_externalquiz`, `clicks_folder`, `clicks_forumng`, `clicks_glossary`, `clicks_homepage`, `clicks_htmlactivity`, `clicks_oucollaborate`, `clicks_oucontent`, `clicks_ouelluminate`, `clicks_ouwiki`, `clicks_page`, `clicks_questionnaire`, `clicks_quiz`, `clicks_repeatactivity`, `clicks_resource`, `clicks_sharedsubpage`, `clicks_subpage`, `clicks_url`, `cognitive_clicks`, `social_clicks`, `oucontent_ratio`, `forumng_ratio`, `quiz_ratio`, `resource_ratio`, `glossary_ratio`, `cognitive_ratio`, `social_ratio`, `activity_diversity`, `activity_entropy` | Chi tiết lượt click và tỷ trọng theo từng loại tài nguyên VLE trên OULAD. |
| **Bài tập & điểm số** | `total_course_assessments`, `due_course_assessments`, `avg_score`, `weighted_avg_score`, `earned_weight_score`, `min_score`, `max_score`, `score_std`, `first_score`, `num_submissions`, `num_submissions_raw`, `submission_rate`, `course_progress_submission_rate`, `avg_days_before_deadline`, `late_submissions`, `late_submission_rate`, `tma1_score`, `tma1_days_early`, `submitted_tma1`, `last_minus_first_score`, `score_trend_slope` | Các cột điểm số (`avg_score`, `weighted_avg_score`, `earned_weight_score`, `min_score`, `max_score`, `score_std`, `first_score`, `tma1_score`) và ngày nộp sớm thiếu được giữ `NaN` trước khi `_clean_df` điền chuẩn In-Fold (`0.0` cho điểm, `-10.0` cho ngày nộp sớm). |

---

### Tab 3 — `🪪 3. Hồ sơ SV (ID)` (Tra cứu Toàn cục 360°)
Tra cứu độc lập với bộ lọc Sidebar trên toàn bộ **`28,785` sinh viên / `32,593` lượt đăng ký** (`Full Cohort`, 5-Fold OOF). Nếu nhập mã `id_student` không tồn tại, giao diện tự gợi ý tối đa 10 mã gần giống để bấm nạp nhanh. Khi có mã hợp lệ, Tab 3 hiển thị đầy đủ **5 khối chuyên sâu**:
1. **Hồ sơ Nhân khẩu học & Toàn bộ Lịch sử Đăng ký:** 5 thẻ thông tin cá nhân (`gender`, `age_band`, `highest_education`, `disability`, `region`, `imd_band`, số lượt đăng ký, tổng tín chỉ) và bảng toàn bộ lượt đăng ký kèm `Risk @25%`, `Risk @50%`, `Risk @75%`, `Risk @100%`, cho phép chọn lượt đăng ký và mốc khảo sát chi tiết.
2. **Chẩn đoán Rủi ro OOF Đa mốc, Exact TreeSHAP & SEDL Radar:**
   - 4 thẻ KPI trạng thái OOF tại mốc chọn + 4 chỉ số hành vi/học tập nhanh.
   - Biểu đồ đường & bảng **Quỹ đạo Rủi ro & Tiến độ OOF qua 4 Mốc (`25% → 50% → 75% → 100%`)**.
   - Biểu đồ **Exact TreeSHAP Top 15 (Parent-Grouped OHE)** hiển thị đóng góp từng biến gốc (đã gộp các biến dummy `region_*`, `code_module_*`, `gender_*`, `disability_*`) kèm kiểm chứng cộng tính log-odds $\sigma(E[f(X)] + \sum \phi_i)$ so với `predict_proba`.
   - **Biểu đồ Radar 4 Chiều Adapted SEDL + SRL** (`Behavioural`, `Cognitive`, `Self-Regulation`, `Social`) so sánh phân vị của sinh viên với trung vị nhóm Đạt cuối kỳ (theo *Cùng học phần* hoặc *Toàn Cohort*).
3. **Hồ sơ Chi tiết Toàn bộ Bài Kiểm tra & Đánh giá:** Biểu đồ điểm từng bài TMA/CMA/Exam tô màu theo trạng thái nộp (đúng/sớm hạn, nộp trễ, bảo lưu *Banked*, chưa nộp) và bảng chi tiết từ `assessments.csv` × `studentAssessment.csv`.
4. **Hồ sơ Tương tác Học liệu VLE Toàn diện:** Trực quan hóa chuỗi click theo *Ngày* (gắn mốc khai giảng, mốc cắt, ngày rút môn, hạn nộp bài) và theo *Tuần*, bảng phân rã đầy đủ **20 loại tài nguyên VLE** tại mốc đang xét so với toàn khóa, cùng expander xem nhật ký gốc từ `studentVle.csv`.
5. **Kho Tra cứu Toàn bộ Đặc trưng Gốc, 114 Biến Mô hình & Xuất Hồ sơ:** Hai tab con tra cứu toàn bộ đặc trưng snapshot qua 4 mốc và toàn bộ 114 biến chuẩn hóa In-Fold + Exact TreeSHAP, kèm nút tải trọn bộ hồ sơ **`ho_so_sv_{id}_{module}_{pres}.json`** và bảng đặc trưng 4 mốc **`dac_trung_4moc_sv_{id}_{module}_{pres}.csv`**.

---

## 6. Xử lý Sự cố Thường gặp

1. **Cổng `8501` đã được sử dụng (Port already in use):**
   - Nếu `start.bat` phát hiện cổng `8501` đang mở, script sẽ mở lại trình duyệt tới `http://localhost:8501`.
   - Nếu cần chạy trên cổng khác, dùng lệnh:
     ```bash
     python -m streamlit run app.py --server.port 8502
     ```
   - Hoặc kiểm tra và dừng tiến trình đang giữ cổng `8501` trên Windows:
     ```powershell
     netstat -ano | findstr :8501
     taskkill /PID <PID_TIM_DUOC> /F
     ```

2. **Lỗi thiếu tệp dữ liệu gốc hoặc gói mô hình (`FileNotFoundError`):**
   - Kiểm tra cấu trúc thư mục đảm bảo `03_Code/Web_Demo/` nằm ngang hàng với `03_Code/Source_Code/`.
   - Xác minh sự tồn tại của các tệp trong `03_Code/Source_Code/models/` (`best_model_5fold_4milestones.joblib`, `best_model_metadata.json`), `03_Code/Source_Code/data/processed/week5_6_snapshots/` (`features_snapshot_{25,50,75,100}pct.csv`), `week6_advanced_features/feature_catalog_week6.csv` và 7 tệp CSV OULAD trong `03_Code/Source_Code/data/raw/` (đặc biệt `studentVle.csv` có dung lượng lớn ~453 MB cho Tab 3).
   - Nếu chưa có các tệp mô hình/snapshot đã xử lý, hãy chạy tuần tự các notebook `01` → `07` trong `03_Code/Source_Code/notebooks/` để tái tạo.

3. **Lỗi `"Khong tim thay Python trong PATH"` hoặc thiếu thư viện (`ModuleNotFoundError`):**
   - Cài đặt Python 3.10+ và tích chọn **"Add python.exe to PATH"** khi cài trên Windows (hoặc kích hoạt đúng virtual environment / Conda environment trước khi chạy `start.bat` hoặc `streamlit run`).
   - Kiểm tra môi trường hiện hành:
     ```bash
     python --version
     python -m pip install -r ../Source_Code/requirements.txt
     ```
   - Nếu Tab 3 chậm khi đọc `studentVle.csv`, đảm bảo đã cài `pyarrow>=14.0.0` (đã có trong `requirements.txt`) để kích hoạt bộ lọc luồng PyArrow tốc độ cao.

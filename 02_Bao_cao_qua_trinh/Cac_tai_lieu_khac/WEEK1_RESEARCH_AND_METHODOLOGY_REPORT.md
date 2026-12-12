# BÁO CÁO NGHIÊN CỨU NỀN TẢNG, KIẾN TRÚC DỮ LIỆU & PHƯƠNG PHÁP LUẬN (TUẦN 1)
## Đề tài: LMS Tiên tiến và Learning Analytics — Dự đoán Nguy cơ Học tập của Sinh viên

---

## 1. MỤC TIÊU VÀ TRẠNG THÁI HOÀN THÀNH

Tuần 1 đã hoàn thành toàn bộ các mục tiêu đề ra theo kế hoạch tổng thể:

| STT | Nhiệm vụ | Trạng thái | Vị trí nội dung / Sản phẩm bàn giao |
|:---:|---|:---:|---|
| **1.1** | Nghiên cứu bài báo Bergdahl et al. (2024) và khung SEDL (4 chiều gốc; điều chỉnh thành Adapted SEDL + Context trên OULAD) | **HOÀN THÀNH** | Mục 3.1 (Tổng quan Tài liệu Nghiên cứu) |
| **1.2** | Tổng hợp 4 bài báo kinh điển về OULAD & Early Prediction (Kuzilek 2017, Hlosta 2017, Umer 2017, Jayaprakash 2014) | **HOÀN THÀNH** | Mục 3.2 – 3.4 (Bài báo liên quan & So sánh) |
| **1.3** | Tìm hiểu cấu trúc OULAD và xây dựng sơ đồ thực thể liên kết | **HOÀN THÀNH** | Mục 4 (Kiến trúc Dữ liệu & Mermaid ERD) |
| **1.4** | Xác định câu hỏi nghiên cứu, giả thuyết và vận hành hóa biến đo lường | **HOÀN THÀNH** | Mục 5 (Câu hỏi Nghiên cứu & Phương pháp luận) |
| **1.5** | Thiết lập môi trường lập trình (Python, packages ML/XAI, cấu trúc thư mục) | **HOÀN THÀNH** | [requirements.txt](../../03_Code/Source_Code/requirements.txt) & [01_data_loading.ipynb](../../03_Code/Source_Code/notebooks/01_data_loading.ipynb) |

---

## 2. TÓM TẮT THIẾT LẬP MÔI TRƯỜNG & CẤU TRÚC DỰ ÁN

### 2.1. Cấu trúc thư mục mã nguồn & tài liệu nộp ĐAMH

```text
Project_I/
├── 01_Bao_cao_tong_hop/          # Báo cáo & Slide tổng hợp cuối kỳ
├── 02_Bao_cao_qua_trinh/         # Báo cáo LaTeX/PDF theo tuần & Cac_tai_lieu_khac/
├── 03_Code/
│   ├── Source_Code/
│   │   ├── data/                 # raw/ (7 CSV của OULAD) & processed/
│   │   ├── models/               # Lưu trữ model weights (.pkl / .joblib / .json)
│   │   ├── notebooks/            # Chuỗi 7 Jupyter Notebooks tự chủ (01..07)
│   │   ├── reports/figures/      # Biểu đồ EDA, Modeling, SHAP plots
│   │   ├── README.md
│   │   └── requirements.txt
│   └── Web_Demo/                 # Ứng dụng Streamlit Dashboard (app.py, start.bat)
└── 04_Tai_lieu_minh_chung/       # Screenshots/, Video_Demo/, Tai_lieu_tham_khao/
```

### 2.2. Môi trường công nghệ
- **Python Version**: `3.12.10`
- **Thư viện nền tảng**: `numpy 2.4.4`, `pandas 3.0.3`, `scipy 1.17.1`
- **Trực quan hóa**: `matplotlib 3.10.9`, `seaborn 0.13.2`
- **Học máy & XAI**: `scikit-learn 1.8.0`, `xgboost 3.4.1`, `lightgbm 4.7.0`, `shap 0.53.0`
- **Giao diện Dashboard**: `streamlit 1.66.0`

### 2.3. Định hướng chuyển tiếp sang Tuần 2
Tuần 2 tập trung vào:
1. Tải và giải nén bộ dữ liệu OULAD vào `data/raw/`.
2. Xây dựng notebook `01_data_loading.ipynb` để kiểm tra toàn vẹn dữ liệu (missing values, types, distribution).
3. Đánh giá phân bố của nhãn `final_result` và kiểm tra liên kết giữa 7 bảng.

---

## 3. TỔNG QUAN TÀI LIỆU NGHIÊN CỨU (LITERATURE REVIEW)

### 3.1. Bài báo nền tảng: Bergdahl et al. (2024)

- **Trích dẫn**: Bergdahl, N., Bond, M., Sjöberg, J., Dougherty, M., & Oxley, E. (2024). *Unpacking student engagement in higher education learning analytics: a systematic review*. International Journal of Educational Technology in Higher Education, 21, 63. DOI: 10.1186/s41239-024-00493-y.
- **Mục tiêu nghiên cứu**: Tổng quan hệ thống (Systematic Review) trên 159 công trình nghiên cứu (124 bài báo tạp chí và 35 bài hội nghị giai đoạn 2011–2023) về cách cộng đồng Learning Analytics (LA) định nghĩa, đo lường và vận hành hóa khái niệm "Student Engagement" trong giáo dục đại học.

#### Framework SEDL (Student Engagement in Digital Learning)
Bài báo phân loại sự tham gia của người học (Engagement) và sự giảm sút tương tác (Disengagement) thành 4 chiều cốt lõi:

| Chiều Engagement | Khái niệm & Ý nghĩa | Chỉ số đo lường trong LA (Engagement Indicators) | Dấu hiệu Disengagement tương ứng |
|---|---|---|---|
| **Behavioural Engagement** (Hành vi) | Mức độ nỗ lực, tham gia thực tế, chuyên cần và tuân thủ các hoạt động học tập. | - Số lượt click (clicks count)<br>- Thời gian trên hệ thống (time-on-task)<br>- Tần suất đăng nhập (login frequency)<br>- Tỷ lệ hoàn thành bài tập (assignment completion rate)<br>- Điểm danh / tham gia buổi học (attendance) | - Không hoàn thành bài tập (Task incompletion)<br>- Vắng mặt kéo dài (Absence)<br>- Đăng nhập thụ động/không tương tác (Lurking)<br>- Rút lui / Bỏ học (Drop out / Withdrawn) |
| **Cognitive Engagement** (Nhận thức) | Mức độ đầu tư trí tuệ, tự điều chỉnh việc học (self-regulation), tư duy phản biện và chiến lược học sâu. | - Tỷ lệ đọc tài liệu vs làm bài kiểm tra<br>- Tần suất xem lại bài giải / tài liệu bổ trợ<br>- Khoảng thời gian nộp bài trước hạn chót (procrastination / submission timeliness)<br>- Tính đều đặn trong chu kỳ học theo tuần | - Hoang mang, lúng túng (Confusion)<br>- Thiếu tập trung, lơ là (Distracted)<br>- Học vẹt, học bề nổi (Superficial processing)<br>- Học dồn vào phút chót (Cramming) |
| **Emotional Engagement** (Cảm xúc) | Thái độ, hứng thú, sự hài lòng, trạng thái tâm lý tích cực đối với khóa học và giảng viên. | - Tương tác tự nguyện (ngoài yêu cầu bắt buộc)<br>- Đánh giá phản hồi khóa học (course feedback/surveys)<br>- Cảm xúc văn bản trong bài viết diễn đàn (Sentiment analysis) | - Chán nản (Boredom)<br>- Thất vọng, bức xúc (Frustration)<br>- Lo lắng quá mức (Anxiety)<br>- Lãnh đạm, thờ ơ (Apathy) |
| **Social Engagement** (Xã hội) | Tương tác giữa người học với bạn học và giảng viên, tinh thần hợp tác, cảm giác gắn kết cộng đồng. | - Số bài viết / phản hồi trên diễn đàn (Forum posts / replies)<br>- Mạng lưới tương tác xã hội (Social Network Analysis - SNA)<br>- Tương tác trong các hoạt động nhóm (Collaborative wiki / peer review) | - Cô lập xã hội (Social isolation)<br>- Bỏ qua ý kiến của bạn học (Ignoring others)<br>- Không tìm kiếm sự trợ giúp khi gặp bế tắc (Giving up on help-seeking) |

#### Phát hiện quan trọng từ bài báo (Key Findings)
1. **Sự mất cân đối nghiêm trọng**: Có tới **95% nghiên cứu LA** chỉ tập trung đo lường **Behavioural Engagement** thông qua log thô (clicks, logins, hits). Các chiều Cognitive, Emotional và Social bị bỏ qua hoặc chỉ được đo lường gián tiếp.
2. **Thiếu tính định lượng đa chiều**: Hầu hết các mô hình cảnh báo sớm (Early Alert Systems) quy đổi "tương tác nhiều = học tốt", dẫn đến sai số lớn khi sinh viên "click ảo" hoặc đăng nhập nhưng không học (passive lurking).
3. **Cơ hội nghiên cứu cho đề tài**: Tận dụng bộ dữ liệu OULAD để trích xuất các đặc trưng đa chiều:
   - *Behavioural*: Tổng số click, số ngày active, số bài nộp đúng hạn.
   - *Cognitive*: Chỉ số nộp bài trước hạn (early submission days), tỷ lệ click tài nguyên kiến thức (`oucontent`, `subpage`) so với tài nguyên đánh giá (`quiz`, `url`).
   - *Social*: Số lần truy cập diễn đàn (`forumng`), hoạt động thảo luận wiki (`ouwiki`).

### 3.2. Bốn bài báo liên quan trọng tâm

#### Paper 1: Giới thiệu Dataset OULAD
- **Tác giả**: Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2017).
- **Tên bài báo**: *Open University Learning Analytics Dataset*. Scientific Data (Nature), 4:170171. DOI: 10.1038/sdata.2017.171.
- **Tóm tắt cốt lõi**:
  - Công bố bộ dữ liệu mở OULAD bao gồm dữ liệu từ The Open University (Anh Quốc) với **32,593 lượt đăng ký học phần** (thuộc **28,785 sinh viên duy nhất**), 22 khóa học qua 4 kỳ (2013B, 2013J, 2014B, 2014J).
  - Cung cấp 7 bảng quan hệ: dữ liệu nhân khẩu học, đăng ký, bài kiểm tra, điểm số và hơn 10.6 triệu bản ghi log tương tác VLE theo từng ngày.
  - Phân loại kết quả học tập thành 4 nhóm: Distinction, Pass, Fail, Withdrawn.
- **Ý nghĩa với dự án**: Cung cấp cấu trúc chuẩn, định dạng dữ liệu và metadata để chuẩn bị pipeline xử lý dữ liệu.

#### Paper 2: Dự đoán sớm sinh viên có nguy cơ (Ouroboros)
- **Tác giả**: Hlosta, M., Zdrahal, Z., & Zendulka, J. (2017).
- **Tên bài báo**: *Ouroboros: Early identification of at-risk students without models based on legacy data*. Proceedings of the 7th International Learning Analytics & Knowledge Conference (LAK '17), pp. 6–15.
- **Tóm tắt cốt lõi**:
  - Đề xuất hệ thống Ouroboros để phát hiện sinh viên có nguy cơ bỏ học/trượt môn ngay từ những tuần đầu tiên mà không cần dữ liệu lịch sử của khóa học đó.
  - Sử dụng đặc trưng tích lũy theo thời gian (running cumulative clicks, running assessment scores).
  - Kết luận: Dự đoán ở mốc 25% - 30% thời lượng khóa học có thể đạt Recall trên 75% cho nhóm sinh viên có nguy cơ, tạo cơ hội vàng để cố vấn học tập can thiệp.
- **Ý nghĩa với dự án**: Định hình bài toán **Early Prediction** tại các mốc thời gian 25%, 50%, và 75% của khóa học.

#### Paper 3: Khai phá quy trình học tập (Process Mining)
- **Tác giả**: Umer, R., Susnjak, T., Mathrani, A., & Suriadi, S. (2017).
- **Tên bài báo**: *On predicting academic performance with process mining in learning analytics*. Journal of Research in Innovative Teaching & Learning, 10(2), 160-176.
- **Tóm tắt cốt lõi**:
  - Không chỉ đếm số lượng click, nghiên cứu xem xét **chuỗi hành vi** (sequences of learning activities) và luồng tương tác giữa các loại tài nguyên.
  - Sinh viên đạt kết quả cao thường có lộ trình học bài bản: xem tài liệu lý thuyết -> làm quiz tự luyện -> tham gia diễn đàn -> nộp bài đánh giá.
  - Sinh viên trượt/bỏ cuộc thường chỉ nhảy thẳng vào bài kiểm tra mà không đọc tài liệu, hoặc có chu kỳ ngắt quãng dài ngày.
- **Ý nghĩa với dự án**: Gợi ý việc tạo đặc trưng tỷ lệ tương tác theo loại tài nguyên (`oucontent`, `forumng`, `quiz`) và độ biến động hoạt động (standard deviation của clicks theo tuần).

#### Paper 4: Hệ thống cảnh báo sớm trong giáo dục đại học
- **Tác giả**: Jayaprakash, S. M., Moody, E. W., Lauría, E. J., Regan, J. R., & Baron, J. D. (2014).
- **Tên bài báo**: *Early alert of academically at-risk students: An open source analytics initiative*. Journal of Learning Analytics, 1(1), 6-47.
- **Tóm tắt cốt lõi**:
  - Triển khai hệ thống cảnh báo sớm mã nguồn mở (Open Academic Analytics Initiative - OAAI).
  - So sánh các mô hình học máy (Logistic Regression, Decision Tree, Naive Bayes, SVM) trong việc phân loại sinh viên at-risk.
  - Nhấn mạnh sự đánh đổi giữa Precision và Recall: trong bài toán giáo dục, **Recall (độ nhạy)** quan trọng hơn Precision vì bỏ sót một sinh viên cần trợ giúp gây hậu quả nghiêm trọng hơn việc cảnh báo nhầm (false alarm).
- **Ý nghĩa với dự án**: Lựa chọn metric đánh giá ưu tiên Recall và F1-Score (hoặc PR-AUC) cho lớp At-Risk, thay vì chỉ dựa vào Accuracy do sự mất cân bằng lớp.

### 3.3. Bảng so sánh tổng hợp các nghiên cứu

| Tiêu chí | Bergdahl et al. (2024) | Kuzilek et al. (2017) | Hlosta et al. (2017) | Umer et al. (2017) | Jayaprakash et al. (2014) | **Đề tài hiện tại** |
|---|---|---|---|---|---|---|
| **Loại hình** | Systematic Review (159 papers) | Dataset Paper & Benchmark | Research Paper (Early Prediction) | Research Paper (Process Mining) | Empirical Study (OAAI System) | Nghiên cứu ứng dụng + Demo XAI |
| **Dataset** | Nhiều nguồn khác nhau | OULAD (32,593 lượt đăng ký / 28,785 SV duy nhất, 22 courses) | OULAD (các module cụ thể) | Dữ liệu Moodle / OULAD | Dữ liệu Sakai LMS (Marist College) | **OULAD (Toàn bộ 7 bảng CSV)** |
| **Mục tiêu chính** | Tổng hợp định nghĩa & chỉ số engagement | Công bố dữ liệu mở cho cộng đồng LA | Phát hiện sớm sinh viên at-risk | Phân tích quy trình học tập | Xây dựng hệ thống cảnh báo sớm | **Phân tích hành vi + Dự đoán sớm + Giải thích mô hình (XAI)** |
| **Nhóm đặc trưng** | 4 chiều: Hành vi, Nhận thức, Cảm xúc, Xã hội | Clicks, nhân khẩu học, điểm số, đăng ký | Clicks tích lũy, điểm bài tập theo tuần | Chuỗi sự kiện, thời gian chuyển đổi trạng thái | Clicks, điểm số, nhân khẩu học | **Adapted SEDL + Context (3 chiều quan sát Behavioural, Cognitive, Social + Demographic & Context; OULAD không có log cảm xúc chủ quan)** |
| **Phương pháp / Mô hình** | Định tính & Phân loại định lượng | Thống kê mô tả | Moving average, Time-series classifiers | Process Mining, Decision Trees | Logistic Regression, Decision Tree, SVM | **Baseline (LogReg, RF) + XGBoost + LightGBM + CatBoost + SHAP** |
| **Mốc thời gian dự đoán** | Không áp dụng | Cuối khóa | Tuần 2 đến tuần 10 | Toàn bộ khóa | Sau 2-4 tuần học | **4 mốc: 25%, 50%, 75%, 100% thời lượng khóa học** |
| **Chỉ số đánh giá** | Số lượng trích dẫn, xu hướng | Phân bố, missing data | Recall, Precision, AUC | F-measure, Accuracy | Recall, Sensitivity, Specificity | **Recall, F1-Score, PR-AUC, ROC-AUC** |
| **Giải thích mô hình (XAI)** | Không | Không | Gián tiếp qua feature importance cơ bản | Biểu đồ luồng quy trình | Cây quyết định trực quan | **SHAP values (Global + Local explanation cho từng SV)** |

### 3.4. Khoảng trống nghiên cứu và đóng góp của dự án

1. **Vận hành hóa đa chiều**: Đa phần các nghiên cứu OULAD trước đây chỉ cộng dồn tổng số click (`sum_click`). Dự án phân rã tương tác theo từng loại `activity_type` và thời điểm để phản ánh chiều nhận thức (Cognitive) và xã hội (Social) theo Bergdahl et al. (2024).
2. **Chống Data Leakage thực sự**: Áp dụng phân chia dữ liệu theo nhóm sinh viên (`StratifiedGroupKFold` theo `id_student`) kết hợp kiểm chứng ngoại suy theo thời gian (**Out-of-Time `2014J`**) và theo môn học mới (**Leave-One-Module-Out — LOMO**), loại bỏ toàn bộ thông tin tương tác sau mốc cutoff thời gian ($T_{25\%}, T_{50\%}, T_{75\%}, T_{100\%}$).
3. **Minh bạch hóa quyết định (Explainability)**: Tích hợp SHAP để giải thích lý do tại sao một sinh viên bị gán nhãn "Nguy cơ", hỗ trợ giảng viên đưa ra hành động can thiệp trúng đích thay vì một kết quả "hộp đen".

---

## 4. KIẾN TRÚC VÀ SƠ ĐỒ QUAN HỆ DỮ LIỆU OULAD (Kuzilek et al., 2017)

### 4.1. Sơ đồ quan hệ thực thể (Entity Relationship Diagram - ERD)

Dưới đây là sơ đồ quan hệ chuẩn giữa 7 bảng dữ liệu của OULAD:

```mermaid
erDiagram
    COURSES ||--o{ ASSESSMENTS : "gồm nhiều bài đánh giá"
    COURSES ||--o{ STUDENT_REGISTRATION : "ghi nhận lượt đăng ký"
    COURSES ||--o{ STUDENT_INFO : "danh sách sinh viên học kỳ"
    COURSES ||--o{ VLE : "chứa các tài nguyên học tập"
    
    ASSESSMENTS ||--o{ STUDENT_ASSESSMENT : "kết quả nộp bài của SV"
    STUDENT_INFO ||--o{ STUDENT_ASSESSMENT : "sinh viên có các bài nộp"
    STUDENT_INFO ||--o{ STUDENT_REGISTRATION : "thời gian vào/ra khóa"
    STUDENT_INFO ||--o{ STUDENT_VLE : "sinh viên thực hiện click"
    
    VLE ||--o{ STUDENT_VLE : "tài nguyên được tương tác"

    COURSES {
        string code_module PK "Mã định danh môn học (AAA-GGG)"
        string code_presentation PK "Kỳ học (2013B, 2013J, 2014B, 2014J)"
        int module_presentation_length "Độ dài kỳ học tính bằng ngày (~240-270 ngày)"
    }

    ASSESSMENTS {
        int id_assessment PK "Mã bài đánh giá"
        string code_module FK "Mã môn học"
        string code_presentation FK "Mã kỳ học"
        string assessment_type "Loại bài: TMA (chấm tay), CMA (máy chấm), Exam (thi)"
        int date "Hạn nộp bài tính theo ngày tương đối (từ ngày bắt đầu)"
        float weight "Trọng số bài thi (%)"
    }

    STUDENT_INFO {
        string code_module PK, FK "Mã môn học"
        string code_presentation PK, FK "Mã kỳ học"
        int id_student PK "Mã định danh sinh viên"
        string gender "Giới tính (M/F)"
        string region "Vùng địa lý tại Anh"
        string highest_education "Trình độ học vấn cao nhất trước khi học"
        string imd_band "Chỉ số thiếu thốn vùng (Index of Multiple Deprivation)"
        string age_band "Nhóm tuổi (0-35, 35-55, >=55)"
        int num_of_prev_attempts "Số lần học lại môn này trước đó"
        int studied_credits "Tổng tín chỉ đang theo học cùng lúc"
        string disability "Tình trạng khuyết tật (Y/N)"
        string final_result "KẾT QUẢ CUỐI KỲ: Distinction, Pass, Fail, Withdrawn"
    }

    STUDENT_REGISTRATION {
        string code_module PK, FK "Mã môn học"
        string code_presentation PK, FK "Mã kỳ học"
        int id_student PK, FK "Mã sinh viên"
        int date_registration "Ngày đăng ký (thường là số âm trước ngày mở khóa)"
        int date_unregistration "Ngày hủy đăng ký / rút lui (null nếu không rút)"
    }

    STUDENT_ASSESSMENT {
        int id_assessment PK, FK "Mã bài đánh giá"
        int id_student PK, FK "Mã sinh viên"
        int date_submitted "Ngày sinh viên nộp bài thực tế"
        int is_banked "1 nếu bảo lưu điểm từ kỳ trước, 0 nếu nộp mới"
        float score "Điểm số đạt được (0-100)"
    }

    VLE {
        int id_site PK "Mã tài nguyên trên hệ thống LMS/VLE"
        string code_module FK "Mã môn học"
        string code_presentation FK "Mã kỳ học"
        string activity_type "Loại tài nguyên: oucontent, forumng, quiz, resource, url..."
        int week_from "Tuần khuyến nghị bắt đầu học"
        int week_to "Tuần khuyến nghị kết thúc"
    }

    STUDENT_VLE {
        string code_module FK "Mã môn học"
        string code_presentation FK "Mã kỳ học"
        int id_student FK "Mã sinh viên"
        int id_site FK "Mã tài nguyên VLE"
        int date "Ngày diễn ra hành động click (tương đối so với start date)"
        int sum_click "Tổng số lần click chuột trong ngày đó"
    }
```

### 4.2. Từ điển dữ liệu chi tiết (Data Dictionary)

1. **`courses.csv` (22 dòng)**:
   - Danh mục các module và kỳ học có trong bộ dữ liệu (`B`: kỳ mùa xuân — February/March; `J`: kỳ mùa thu — October).
   - `module_presentation_length`: Tổng số ngày khóa học diễn ra chính thức (từ ngày 0 đến khi bế giảng, thường từ 234 đến 269 ngày).
2. **`studentInfo.csv` (32,593 dòng)**:
   - Bảng trung tâm chứa thông tin nhân khẩu học và kết quả học tập cuối cùng.
   - **Khóa chính kết hợp (Composite Key)**: `(code_module, code_presentation, id_student)`. Một sinh viên (`id_student`) có thể đăng ký nhiều môn hoặc học lại nhiều kỳ khác nhau.
   - **Biến mục tiêu (`final_result`)**: `Pass` (Đỗ), `Distinction` (Đỗ xuất sắc), `Fail` (Trượt), `Withdrawn` (Rút lui/bỏ học giữa chừng).
3. **`studentRegistration.csv` (32,593 dòng)**:
   - `date_registration`: Ngày đăng ký so với mốc bắt đầu môn học (giá trị âm nghĩa là đăng ký trước ngày khai giảng, ví dụ `-30`).
   - `date_unregistration`: Ngày sinh viên hủy môn. Giá trị `NaN` (`22,521` lượt) biểu thị sinh viên không làm thủ tục rút môn. Trong **10,072** lượt có giá trị ở cột này, có **10,063** lượt mang nhãn `Withdrawn` và **9** lượt ngoại lệ mang nhãn `Fail`; đồng thời có **93** lượt `Withdrawn` bị khuyết `date_unregistration`.
4. **`assessments.csv` (206 dòng)**:
   - `assessment_type`: `TMA` (Tutor-Marked Assessment), `CMA` (Computer-Marked Assessment), `Exam` (Bài thi kết thúc môn).
   - `weight`: Trọng số bài thi theo `%` tổng điểm môn học; `date`: Hạn chót nộp bài tính từ ngày `0`.
5. **`studentAssessment.csv` (173,912 dòng)**:
   - `score`: Điểm số bài nộp thang điểm `0–100`.
   - `date_submitted`: Ngày nộp bài thực tế (`<= assessments.date` là nộp đúng/trước hạn; `> assessments.date` là nộp trễ hạn).
   - `is_banked`: Cờ báo điểm bảo lưu từ kỳ trước.
6. **`vle.csv` (6,364 dòng)**:
   - Danh mục tài nguyên trực tuyến trên VLE Moodle (`oucontent`, `forumng`, `quiz`, `homepage`, `subpage`, `resource`, `url`, `ouwiki`, ...).
7. **`studentVle.csv` (10,655,280 dòng)**:
   - Bảng log tương tác lớn nhất: mỗi bản ghi thể hiện *Sinh viên X vào ngày Y đã click vào tài nguyên Z tổng cộng N lần*.
   - `date < 0`: Tương tác trước ngày khai giảng; `date >= 0`: Tương tác trong khóa học.

### 4.3. Cơ chế nối dữ liệu (Join Keys & Cardinality)

| Bảng nguồn (Left) | Bảng đích (Right) | Cột nối (Join Keys) | Quan hệ (Cardinality) |
|---|---|---|---|
| `courses` | `assessments` | `code_module`, `code_presentation` | 1 - N |
| `courses` | `vle` | `code_module`, `code_presentation` | 1 - N |
| `courses` | `studentInfo` | `code_module`, `code_presentation` | 1 - N |
| `studentInfo` | `studentRegistration` | `code_module`, `code_presentation`, `id_student` | 1 - 1 |
| `studentInfo` | `studentAssessment` | `id_student` (lọc theo `id_assessment` thuộc môn) | 1 - N |
| `assessments` | `studentAssessment` | `id_assessment` | 1 - N |
| `vle` | `studentVle` | `id_site` (`code_module`, `code_presentation`) | 1 - N |
| `studentInfo` | `studentVle` | `code_module`, `code_presentation`, `id_student` | 1 - N |

### 4.4. Bài toán phân loại & gán nhãn mục tiêu (Target Mapping)

| final_result gốc | Số lượng & Tỷ lệ thực tế ($N = 32{,}593$ lượt đăng ký) | Bài toán Nhị phân (Binary - Chính) | Bài toán 4-lớp (Multi-class) |
|---|---|---|---|
| **Distinction** | **9.28%** (3,024) | **0 (Not At-Risk / Thành công)** | 0 - Distinction |
| **Pass** | **37.93%** (12,361) | **0 (Not At-Risk / Thành công)** | 1 - Pass |
| **Fail** | **21.64%** (7,052) | **1 (At-Risk / Nguy cơ)** | 2 - Fail |
| **Withdrawn** | **31.16%** (10,156) | **1 (At-Risk / Nguy cơ)** | 3 - Withdrawn |

**Tổng tỷ lệ phân loại nhị phân (trên 32,593 lượt đăng ký của 28,785 sinh viên duy nhất)**:
- **0 (Not At-Risk)**: **47.20%** (15,385 lượt)
- **1 (At-Risk)**: **52.80%** (17,208 lượt — lớp đa số nhẹ)

> Dữ liệu nhị phân có tỷ lệ cân bằng hợp lý (`47.20%` vs `52.80%`), nhưng trong nhóm `At-Risk` có sự khác biệt hành vi rõ rệt giữa sinh viên trượt (`Fail` — vẫn học đến cuối) và sinh viên bỏ ngang (`Withdrawn` — dừng tương tác sớm).

---

## 5. CÂU HỎI NGHIÊN CỨU VÀ PHƯƠNG PHÁP LUẬN (METHODOLOGY)

### 5.1. Hệ thống câu hỏi nghiên cứu và giả thuyết

#### Câu hỏi nghiên cứu 1 (RQ1): Mối tương quan giữa tương tác LMS và kết quả học tập
> **RQ1**: *Các chỉ số tương tác nào trên LMS (số lượt click, tính chuyên cần, hành vi nộp bài) có mối tương quan và khả năng phân biệt mạnh nhất đối với kết quả học tập cuối kỳ của sinh viên?*

- **Giả thuyết H1a (Hành vi)**: Sinh viên đạt kết quả cao (Pass/Distinction) có tổng số lượt click (`total_clicks`) và số ngày hoạt động (`active_days`) cao hơn có ý nghĩa thống kê ($p < 0.001$) so với nhóm có nguy cơ (Fail/Withdrawn).
- **Giả thuyết H1b (Nhận thức)**: Sinh viên chủ động chuẩn bị bài trước khai giảng (`pre_course_clicks > 0`) và nộp bài trước hạn (`submission_delay < 0`) có xác suất vượt qua môn học cao hơn đáng kể.
- **Giả thuyết H1c (Xã hội)**: Mức độ tương tác trên diễn đàn (`forumng_clicks`) tỷ lệ thuận với khả năng duy trì khóa học, giúp giảm thiểu tỷ lệ rút lui (Withdrawn).

#### Câu hỏi nghiên cứu 2 (RQ2): Khả năng cảnh báo sớm (Early At-Risk Prediction)
> **RQ2**: *Mô hình học máy có thể phát hiện sinh viên có nguy cơ gặp khó khăn sớm tới mức độ nào (trước 25%, 50%, 75% thời lượng khóa học) mà vẫn đảm bảo độ tin cậy thực tiễn ($\text{Recall} \ge 75\%$, $\text{ROC-AUC} \ge 0.80$, $\text{F1-Score} \ge 0.70$)?*

- **Cơ sở thiết lập 3 tiêu chuẩn nghiệm thu RQ2**:
  - **$\text{ROC-AUC} \ge 0.80$**: Kế thừa trực tiếp ngưỡng phân tách mức *tốt/xuất sắc* (*excellent discrimination*: $0.80 \le \text{AUC} < 0.90$) theo Hosmer, Lemeshow & Sturdivant (2013, tr. 177).
  - **$\text{Recall} \ge 75\%$**: Chỉ tiêu thực tiễn do đề tài xác lập, neo theo vùng hiệu năng độ nhạy cảnh báo sớm $74\%$–$80\%$ tại mốc $25\%$ học kỳ của hệ thống OAAI (Jayaprakash et al., 2014) và đặt cao hơn rõ rệt mức đối chuẩn sớm trên OULAD của Adnan et al. (2021) ($\text{Recall} \approx 59\%$ ở mốc $20\%$).
  - **$\text{F1-Score} \ge 0.70$**: Ràng buộc cân bằng của đề tài nhằm ngăn mô hình hạ ngưỡng quá mức gây quá tải cảnh báo giả (*alert fatigue*); về mặt toán học, tại $\text{Recall} = 0.75$, điều kiện $F_1 \ge 0.70$ đòi hỏi $\text{Precision} \ge 0.656$, đồng thời vượt mức $F_1 \approx 0.59$ của Adnan et al. (2021).
- **Giả thuyết H2a**: Tại mốc 25% thời lượng khóa học (~tuần 6–8), các mô hình dựa trên gradient boosting (XGBoost / LightGBM) có thể phát hiện ít nhất 70% sinh viên có nguy cơ bỏ cuộc sớm (Withdrawn).
- **Giả thuyết H2b**: Khi bổ sung thêm dữ liệu điểm số bài tập đầu tiên tại mốc 50% thời lượng, hiệu năng dự đoán (F1-score và PR-AUC) sẽ tăng vọt so với chỉ sử dụng dữ liệu click thuần túy.

#### Câu hỏi nghiên cứu 3 (RQ3): Giải thích mô hình và các yếu tố quyết định (Explainability & XAI)
> **RQ3**: *Những đặc trưng nào đóng vai trò then chốt nhất trong việc dẫn dắt dự đoán của mô hình, và SHAP (SHapley Additive exPlanations) có thể cung cấp gợi ý can thiệp sư phạm khả thi cho từng sinh viên cụ thể như thế nào?*

- **Giả thuyết H3a**: Đặc trưng nỗ lực tương tác theo thời gian gần nhất (recency of interaction và inactivity gap) có giá trị SHAP vượt trội hơn các yếu tố nhân khẩu học tĩnh (tuổi, giới tính, vùng miền).
- **Giả thuyết H3b**: Phân tích SHAP waterfall plot cho từng cá nhân có thể chỉ ra chính xác điểm nghẽn của từng sinh viên (ví dụ: điểm bài 1 thấp kết hợp ngừng truy cập diễn đàn 2 tuần liền).

### 5.2. Vận hành hóa đặc trưng theo khung Adapted SEDL + Context (Bergdahl et al., 2024)

Khung SEDL gốc của Bergdahl et al. (2024) gồm 4 chiều: *Behavioural*, *Cognitive*, *Emotional* và *Social*. Do nhật ký clickstream và bảng điểm của OULAD không ghi nhận trực tiếp các trạng thái cảm xúc chủ quan (*enjoyment, frustration, anxiety* — thuộc chiều *Emotional* theo Bergdahl et al., 2024, tr. 24), nghiên cứu không gán ép biến tĩnh thành cảm xúc mà vận hành hóa trung thực thành khung **Adapted SEDL + Context** gồm **3 chiều tương tác quan sát được** (`Behavioural`, `Cognitive`, `Social`) kết hợp nhóm biến nền tảng **`Demographic & Context`**:

```text
                      ┌────────────────────────────────────────┐
                      │     DỮ LIỆU GỐC OULAD (7 CSVs)        │
                      └──────────────────┬─────────────────────┘
                                         │
        ┌──────────────────┬─────────────┴───────┬──────────────────┐
        ▼                  ▼                     ▼                  ▼
┌──────────────┐   ┌──────────────┐      ┌──────────────┐   ┌──────────────┐
│  BEHAVIOURAL │   │  COGNITIVE   │      │    SOCIAL    │   │ DEMOGRAPHIC  │
│  ENGAGEMENT  │   │  ENGAGEMENT  │      │  ENGAGEMENT  │   │  & CONTEXT   │
├──────────────┤   ├──────────────┤      ├──────────────┤   ├──────────────┤
│- Total clicks│   │- Early submit│      │- Forum clicks│   │- Highest edu │
│- Active days │   │- Content ratio│     │- Forum days  │   │- IMD band    │
│- Clicks/day  │   │- Quiz clicks │      │- Wiki clicks │   │- Age band    │
│- Pre-clicks  │   │- Regularity  │      │- Collab score│   │- Prev attempt│
│- Last active │   │- Mean score  │      │              │   │- Credits     │
└──────────────┘   └──────────────┘      └──────────────┘   └──────────────┘
```

#### Bảng định nghĩa đặc trưng cốt lõi:

| Nhóm đặc trưng | Tên đặc trưng | Cách tính toán từ OULAD | Ý nghĩa sư phạm |
|---|---|---|---|
| **Behavioural** | `total_clicks` | $\sum \text{sum\_click}$ trong khoảng thời gian quan sát | Tổng khối lượng nỗ lực học tập |
| **Behavioural** | `active_days` | Số ngày duy nhất có tương tác ($\text{count}(\text{distinct date})$) | Độ kiên trì và thói quen học tập |
| **Behavioural** | `clicks_per_active_day` | $\text{total\_clicks} / \text{active\_days}$ | Cường độ tương tác trong mỗi phiên học |
| **Behavioural** | `pre_course_clicks` | Clicks với $\text{date} < 0$ | Sự sẵn sàng và tính chủ động trước khóa học |
| **Behavioural** | `days_since_last_activity` | Ngày cutoff trừ đi ngày tương tác cuối cùng | Nguy cơ "rơi rụng" (disengagement drop-off) |
| **Cognitive** | `avg_submission_delay` | Trung bình $(\text{date\_submitted} - \text{assessment.date})$ | Thói quen nộp bài sớm hay trì hoãn (procrastination) |
| **Cognitive** | `oucontent_ratio` | $\text{clicks}_{\text{oucontent}} / \text{total\_clicks}$ | Mức độ chú trọng đọc tài liệu lý thuyết cốt lõi |
| **Cognitive** | `quiz_attempt_ratio` | $\text{clicks}_{\text{quiz}} / \text{total\_clicks}$ | Nỗ lực tự đánh giá kiến thức |
| **Cognitive** | `study_regularity_std` | Độ lệch chuẩn số click giữa các tuần | Tính ổn định hay học dồn (cramming) |
| **Cognitive** | `avg_assessment_score` | Trung bình trọng số điểm các bài đã nộp trước cutoff | Năng lực học tập hiện tại |
| **Social** | `forum_clicks` | Clicks vào tài nguyên có `activity_type == 'forumng'` | Tương tác trao đổi trên cộng đồng môn học |
| **Social** | `forum_ratio` | $\text{clicks}_{\text{forumng}} / \text{total\_clicks}$ | Tỷ trọng giao tiếp xã hội trong hành vi học |
| **Social** | `wiki_clicks` | Clicks vào tài nguyên có `activity_type == 'ouwiki'` | Sự tham gia vào các hoạt động học tập hợp tác |
| **Demographic** | `studied_credits` | Giá trị nguyên từ `studentInfo` | Áp lực tải học tập của sinh viên |
| **Demographic** | `num_of_prev_attempts` | Số lần học lại môn từ `studentInfo` | Tiền sử gặp khó khăn học thuật |
| **Demographic** | `highest_education_enc` | Mã hóa thứ bậc trình độ học vấn | Nền tảng học vấn đầu vào |
| **Demographic** | `imd_band_enc` | Mã hóa mức độ điều kiện kinh tế xã hội vùng | Yếu tố ngoại cảnh tác động |

### 5.3. Thiết kế thực nghiệm và phòng chống Data Leakage

#### Thiết lập các mốc thời gian Early Prediction
Đối với mỗi khóa học có độ dài $L$ ngày (từ `courses.module_presentation_length`):
- **Mốc 25% ($T_{25\%} = 0.25 \times L$)**: Thường rơi vào khoảng ngày 60. Tại mốc này sinh viên thường chỉ mới nộp 0 hoặc 1 bài TMA đầu tiên.
- **Mốc 50% ($T_{50\%} = 0.50 \times L$)**: Khoảng ngày 120. Đã có 2–3 bài kiểm tra, xu hướng tương tác đã bộc lộ rõ.
- **Mốc 75% ($T_{75\%} = 0.75 \times L$)**: Khoảng ngày 180. Chuẩn bị bước vào giai đoạn ôn thi cuối kỳ.

> **Quy tắc vàng chống Data Leakage**: Khi huấn luyện và đánh giá mô hình tại mốc $T$:
> 1. Toàn bộ bản ghi log trong `studentVle` có $\text{date} > T$ **bắt buộc phải bị loại bỏ hoàn toàn**.
> 2. Toàn bộ bài nộp trong `studentAssessment` có $\text{date\_submitted} > T$ **bắt buộc không được đưa vào tính điểm**.
> 3. Tuyệt đối không dùng thông tin `date_unregistration` làm đặc trưng đầu vào (vì nếu sinh viên có ngày hủy môn trước cuối khóa thì 100% là Withdrawn, gây rò rỉ nhãn nghiêm trọng).

#### Chiến lược chia dữ liệu (Validation Strategy)
- Không dùng `Random Split` thông thường trên toàn bộ lượt đăng ký, vì một sinh viên có thể đăng ký nhiều môn học/kỳ học dẫn đến rò rỉ thông tin cá nhân (*identity/group leakage*).
- Kết hợp hai trục thẩm định bổ trợ nhau:
  - **Trục thẩm định chính (`StratifiedGroupKFold`, 5-Fold theo `id_student`)**: Đảm bảo 100% sinh viên độc lập giữa Train và Test trong từng Fold, kèm tiền xử lý **100% In-Fold**.
  - **Trục thẩm định ngoại suy thực tế (`Out-of-Time 2014J` & `Leave-One-Module-Out`)**: Huấn luyện trên các kỳ trước (`2013B`, `2013J`, `2014B`, loại bỏ sinh viên trùng lặp và hiệu chỉnh ngưỡng trên `2014B`) để kiểm thử trên kỳ tương lai `2014J`, đồng thời đánh giá khả năng khái quát hóa cho học phần mới mở (LOMO).

### 5.4. Bộ chỉ số đánh giá (Evaluation Metrics)

Trong bài toán giáo dục cảnh báo nguy cơ:
- $TP$ (True Positive): Sinh viên at-risk và được mô hình dự đoán đúng là at-risk.
- $FN$ (False Negative): Sinh viên at-risk nhưng mô hình bỏ sót (nguy cơ bị trượt hoặc bỏ học mà không được trợ giúp).
- $FP$ (False Positive): Sinh viên bình thường nhưng bị cảnh báo nhầm (giảng viên tốn công liên hệ nhưng không gây hại lớn).
- $TN$ (True Negative): Sinh viên bình thường và mô hình dự đoán bình thường.

Do tính chất can thiệp giáo dục, nghiên cứu ưu tiên **Recall** của lớp At-Risk:

$$\text{Recall} = \frac{TP}{TP + FN}$$

$$\text{Precision} = \frac{TP}{TP + FP}$$

$$F_1\text{-Score} = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$

Ngoài ra, sử dụng **PR-AUC (Precision-Recall Area Under Curve)** và **ROC-AUC** để đánh giá toàn diện khả năng xếp hạng rủi ro (risk ranking) của mô hình độc lập với ngưỡng phân loại (threshold).

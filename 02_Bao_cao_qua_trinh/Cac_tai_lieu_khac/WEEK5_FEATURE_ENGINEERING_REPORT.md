# BÁO CÁO KỸ THUẬT FEATURE ENGINEERING & LÁT CẮT THỜI GIAN CẢNH BÁO SỚM (TEMPORAL SNAPSHOTS)
## Tuần 5: Trích xuất Đặc trưng Cơ bản, Đa dạng Học liệu (SEDL Proxies) & Đối sánh Snapshot 25%/50%/75%/100%
## Đề tài: LMS Tiên tiến và Learning Analytics (Học máy Dự đoán Nguy cơ Học tập Sinh viên OULAD)

---

## 1. TỔNG QUAN TIẾN ĐỘ TUẦN 5

Toàn bộ các mục tiêu trọng tâm của Tuần 5 theo Kế hoạch Dự án LMS Learning Analytics đã được hoàn thành 100% thông qua lớp `OULADFeatureEngineer`, bộ kiểm thử tự động (**12/12 unit tests Tuần 5 PASSED**) tích hợp hoàn toàn trong Jupyter Notebook [`notebooks/04_feature_engineering.ipynb`](file:///c:/Users/mrore/Project_I/notebooks/04_feature_engineering.ipynb), xuất bản **5 biểu đồ phân tích chuyên sâu** (`21_*.png` đến `25_*.png` tại `reports/figures/`), cùng bảng danh mục đặc trưng chuẩn hóa gồm **76 đặc trưng** tại [`data/processed/week5_feature_engineering/feature_catalog_week5.csv`](file:///c:/Users/mrore/Project_I/data/processed/week5_feature_engineering/feature_catalog_week5.csv).

| Mã CV | Nội dung công việc Tuần 5 | Trạng thái | Sản phẩm đầu ra |
|:---:|---|:---:|---|
| **T5.1** | **Click-based Features (Behavioural)**: `total_clicks`, `active_days`, `clicks_per_day`, `daily_click_mean`, `click_std`, `click_cv`, `active_days_ratio`, `pre_course_clicks`, `active_span_days` | Hoàn thành | Bảng đặc trưng & [21_feature_engineering_taxonomy_and_distributions.png](file:///c:/Users/mrore/Project_I/reports/figures/21_feature_engineering_taxonomy_and_distributions.png) |
| **T5.2** | **Activity-based Features (SEDL Proxies)**: 20 loại `activity_type` (gồm `clicks_glossary`), độ đa dạng học liệu `activity_diversity` và độ hỗn loạn Shannon `activity_entropy` | Hoàn thành | [22_activity_diversity_and_entropy_analysis.png](file:///c:/Users/mrore/Project_I/reports/figures/22_activity_diversity_and_entropy_analysis.png) |
| **T5.3** | **Assessment-based Features**: `weighted_avg_score`, `earned_weight_score`, `first_score`, `tma1_score`, `submission_rate` (Loại trừ tuyệt đối bài thi `Exam` để triệt tiêu Target Leakage) | Hoàn thành | [23_assessment_trajectory_and_weighted_scores.png](file:///c:/Users/mrore/Project_I/reports/figures/23_assessment_trajectory_and_weighted_scores.png) |
| **T5.4** | **Demographics & Context**: Tải học tập `studied_credits`, tiền sử học vụ `num_of_prev_attempts`, độ tuổi, học vấn, kinh tế vùng `imd_band`, cờ `credit_overload` | Hoàn thành | Danh mục `feature_catalog_week5.csv` |
| **T5.5** | **Temporal Snapshot Modeling (Zero Leakage)**: Trích xuất 4 lát cắt thời gian $25\%$, $50\%$, $75\%$, $100\%$ khóa học (`date <= cutoff_day` và `date_submitted <= cutoff_day`) | Hoàn thành | 4 file CSV snapshot ($32,593 \times 113$ cột Tuần 5–6) tại `data/processed/week5_6_snapshots/` |
| **T5.6** | **Cohort Management**: Quản lý và đối sánh Full Cohort ($N=32,593$), Pre-Course Active Cohort ($N=29,915$) và Dynamic Active Cohort tại từng mốc thời gian cắt | Hoàn thành | Bảng thống kê động học sinh viên rút môn |
| **T5.7** | **Feature Importance Ranking**: Đo lường Point-Biserial $r$, Spearman $\rho$, Cohen's $d$, Mutual Information và Random Forest Importance (Gini & Permutation) | Hoàn thành | [25_preliminary_feature_importance_ranking.png](file:///c:/Users/mrore/Project_I/reports/figures/25_preliminary_feature_importance_ranking.png) & `feature_importance_week5.json` |
| **T5.8** | **Benchmark Thực nghiệm Học máy**: Huấn luyện đối kháng 92 cấu hình mô hình (Random Forest, Logistic Regression, Decision Tree) qua các mốc snapshot và chiến lược chia tập | Hoàn thành | [24_snapshot_progression_25_50_75_100.png](file:///c:/Users/mrore/Project_I/reports/figures/24_snapshot_progression_25_50_75_100.png) & `week5_experiment_metrics.json` |

---

## 2. CHI TIẾT KỸ THUẬT 4 NHÓM ĐẶC TRƯNG TUẦN 5 (T5.1 – T5.4)

Dựa trên khung lý thuyết Gắn kết Học tập Số (Student Engagement in Digital Learning – SEDL; Bergdahl et al., 2024; Bond & Bedenlier, 2019), nghiên cứu vận hành hóa cấu trúc **Adapted SEDL + Context** (3 chiều quan sát được *Behavioural, Cognitive, Social* từ nhật ký clickstream & học vụ kết hợp nhóm *Demographic & Context*, do OULAD thiếu khảo sát tâm lý tự khai báo cho chiều *Emotional* theo Bergdahl et al., 2024, tr. 24), mở rộng và chuẩn hóa toàn diện không gian đặc trưng từ **$p = 63$ đặc trưng cơ sở ban đầu** ở Tuần 4 (tương ứng **$64$ cột mã hóa baseline** khi bổ sung cờ chỉ báo nộp bài `submitted_tma1`) lên **$p = 76$ đặc trưng danh mục số học** (tương ứng **$98$ biến sau mã hóa One-Hot đa biến**) phân loại theo 4 nhóm kỹ thuật.

> **Ghi chú phương pháp luận về chiều Cảm xúc (Emotional / Affective Engagement) trong khung SEDL**:  
> Khung lý thuyết SEDL toàn diện bao gồm 4 chiều tương tác: Hành vi (Behavioural), Nhận thức (Cognitive), Cảm xúc (Emotional) và Xã hội (Social). Trong đề tài này, dữ liệu vết tương tác clickstream LMS khách quan của OULAD phản ánh trực tiếp 3 chiều: Hành vi (tần suất, cường độ, tính bền bỉ click và nộp bài), Nhận thức (tiến trình điểm số, học liệu lý thuyết/bài tập) và Xã hội (diễn đàn `forumng`, wiki `ouwiki`), bên cạnh Bối cảnh nhân khẩu học (Demographics & Context). Trạng thái cảm xúc tức thời của người học (như hứng thú, chán nản, âu lo môn học) không thể đo lường trực tiếp từ nhật ký máy chủ LMS nếu thiếu khảo sát tâm lý tự khai báo (self-reports) hoặc thiết bị đo sinh trắc thời gian thực — đây là một giới hạn tự nhiên đã được kiểm chứng và chấp nhận rộng rãi trong y văn Learning Analytics quốc tế (Bergdahl et al., 2024).

### 2.1. Nhóm 5.1: Đặc trưng Tương tác Hành vi (Click-based Behavioral Engagement)
Nhóm đặc trưng đo lường mức độ chuyên cần, thời lượng và cường độ học tập của sinh viên:
- `total_clicks`: Tổng số lượt nhấp chuột trên hệ sinh thái LMS tính đến thời điểm $T_{\text{cutoff}}$.
- `active_days`: Số ngày duy nhất có phát sinh tương tác ($\text{count}(\text{distinct date})$) với $\text{date} \le T_{\text{cutoff}}$.
- `clicks_per_day`: Cường độ tương tác trung bình trên toàn bộ thời lượng lịch khóa học đã trôi qua:
  $$\text{clicks\_per\_day} = \frac{\text{total\_clicks}}{\max(1.0, T_{\text{cutoff}})}$$
- `daily_click_mean` (`clicks_per_active_day`): Cường độ tương tác trung bình trong các ngày có học tập:
  $$\text{daily\_click\_mean} = \begin{cases} \frac{\text{total\_clicks}}{\text{active\_days}}, & \text{active\_days} > 0 \\ 0.0, & \text{active\_days} = 0 \end{cases}$$
- `click_std` (`daily_click_std`): Độ lệch chuẩn số click mỗi ngày trên các ngày có hoạt động ($\text{ddof}=1$), bằng $0.0$ nếu $\text{active\_days} \le 1$.
- `click_cv`: Hệ số biến thiên cường độ học tập ($\text{click\_std} / \text{daily\_click\_mean}$ nếu $\text{daily\_click\_mean} > 0$), đo tính ổn định hay đột biến bất thường.
- `active_days_ratio`: Tỷ lệ ngày có học tập trong kỳ học: $\text{active\_days\_in\_course} / \max(1.0, T_{\text{cutoff}})$, với $\text{active\_days\_in\_course}$ chỉ tính các ngày $0 \le \text{date} \le T_{\text{cutoff}}$.
- `pre_course_clicks` & `has_pre_course_clicks`: Lượt click và cờ tương tác trước ngày khai giảng ($\text{date} < 0$).
- `first_click_day`, `last_click_day`, `active_span_days`: Khoảng cách thời gian từ ngày học đầu tiên đến ngày học cuối cùng tính đến mốc $T_{\text{cutoff}}$ có xử lý điều kiện biên triệt để:
  $$\text{active\_span\_days} = \begin{cases} \text{last\_click\_day} - \text{first\_click\_day} + 1, & \text{active\_days} > 0 \\ 0.0, & \text{active\_days} = 0 \end{cases}$$

Biểu đồ minh họa: [reports/figures/21_feature_engineering_taxonomy_and_distributions.png](file:///c:/Users/mrore/Project_I/reports/figures/21_feature_engineering_taxonomy_and_distributions.png)

### 2.2. Nhóm 5.2: Đặc trưng Theo Loại Tài nguyên & Đại diện Khung SEDL (Activity-based & SEDL Proxies)
- **Bao phủ toàn diện 20 loại tài nguyên VLE**:
  Thay vì chỉ lấy 8 nhóm rút gọn như Tuần 3, pipeline Tuần 5 trích xuất đầy đủ 20 loại tài nguyên: `oucontent`, `forumng`, `quiz`, `resource`, `homepage`, `subpage`, `url`, `glossary`, `ouwiki`, `page`, `questionnaire`, `dataplus`, `externalquiz`, `oucollaborate`, `ouelluminate`, `dualpane`, `repeatactivity`, `htmlactivity`, `sharedsubpage`, `folder`.
- **Độ đa dạng học liệu (`activity_diversity`)**:
  Đếm số loại tài nguyên khác nhau mà sinh viên đã truy cập trên tổng số 20 loại ($0 \le \text{activity\_diversity} \le 20$). Sinh viên Not At-Risk có độ đa dạng đạt $8.03$ (mốc 25%) và $9.16$ (mốc 100%), cao vượt trội so với nhóm At-Risk ($5.54$ ở mốc 25% và $5.78$ ở mốc 100%; Cohen's $d = 1.05$).
- **Độ hỗn loạn Shannon Entropy (`activity_entropy`)**:
  Đo lường mức độ phân bổ đều đặn hay thiên lệch vào một loại học liệu duy nhất:
  $$H = \begin{cases} -\sum_{k=1}^{K} p_k \ln(p_k), & \text{total\_clicks} > 0 \quad (\text{với } p_k = \frac{\text{clicks}_k}{\text{total\_clicks}} > 0) \\ 0.0, & \text{total\_clicks} = 0 \end{cases}$$
  với $0 \le H \le \ln(20) \approx 2.996$. Nhóm Not At-Risk có entropy trung bình đạt $1.46 - 1.49$, phản ánh hành vi học tập cân bằng giữa đọc bài giảng (`oucontent`), làm quiz (`quiz`), thảo luận (`forumng`) và tra cứu (`resource`/`glossary`), trong khi nhóm At-Risk có entropy thấp ($1.10 - 1.11$) do chủ yếu chỉ truy cập trang chủ (`homepage`) rồi thoát.

Biểu đồ minh họa: [reports/figures/22_activity_diversity_and_entropy_analysis.png](file:///c:/Users/mrore/Project_I/reports/figures/22_activity_diversity_and_entropy_analysis.png)

### 2.3. Nhóm 5.3: Đặc trưng Bài kiểm tra & Điểm số (Assessment-based & Trajectory)
- **Quy tắc Vàng Loại bỏ Bài thi Cuối kỳ (`Exam Strictly Excluded`) & Kiểm soát Bài chuyển điểm (`is_banked`)**:
  Trong OULAD có 24 bài đánh giá dạng `Exam` diễn ra vào cuối khóa (ngày 240-261). Việc tính gộp `Exam` vào đặc trưng đầu vào sẽ gây ra hiện tượng rò rỉ nhãn (Target Leakage) và làm sai lệch chỉ số nộp bài. Pipeline Tuần 5 **chỉ tính toán trên các bài Coursework (TMA và CMA, tổng cộng 182 bài toàn bộ dataset)**. Đồng thời, để chống rò rỉ dữ liệu thời gian ở các mốc sớm đối với bài được bảo lưu từ kỳ trước (`is_banked == 1`, vốn có `date_submitted = -1` trong OULAD), bài `is_banked` **chỉ được tính vào điểm số và tỷ lệ hoàn thành khi lịch hạn nộp của bài đó thực sự đã đến (`date <= cutoff_day`)**, và bị loại khỏi phép tính mức độ nộp sớm/trễ (`avg_days_before_deadline`) để không tạo khoảng cách ngày nộp giả tạo.
- **Điểm trung bình có trọng số (`weighted_avg_score` - Cognitive Performance)**:
  $$\text{weighted\_avg\_score} = \begin{cases} \frac{\sum_{i \in \text{Graded}} \text{score}_i \times \text{weight}_i}{\sum_{i \in \text{Graded}} \text{weight}_i}, & \sum_{i \in \text{Graded}} \text{weight}_i > 0 \\ 0.0, & \sum_{i \in \text{Graded}} \text{weight}_i = 0 \end{cases}$$
  phản ánh năng lực học vụ chính xác hơn điểm trung bình cộng số học.
- **Điểm tích lũy thực tế (`earned_weight_score` - Cognitive Achievement)**:
  $$\text{earned\_weight\_score} = \frac{\sum_{i \in \text{Graded}} \text{score}_i \times \text{weight}_i}{100.0}$$
  Biến này đo lường tỷ lệ điểm khóa học mà sinh viên đã cầm chắc trong tay. Tại mốc 25%, sinh viên Not At-Risk đã tích lũy $15.61\%$ so với $6.42\%$ của nhóm At-Risk; tại mốc 100%, tỷ lệ tích lũy là $65.57\%$ so với $14.33\%$ (Cohen's $d = 2.197$).
- **Điểm bài kiểm tra đầu tiên thực tế (`first_score` - Cognitive Early Signal)**:
  Điểm của bài kiểm tra đầu tiên mà sinh viên thực tế đã nộp (theo trình tự đến hạn/nộp hợp lệ đến $T_{\text{cutoff}}$).
- **Tỷ lệ nộp bài theo hạn nộp trước mắt (`submission_rate` - Behavioural Task Completion)**:
  Được chuẩn hóa chuẩn xác theo số bài tập **thực tế đã đến hạn tính đến thời điểm $T_{\text{cutoff}}$** (`due_course_assessments`):
  $$\text{submission\_rate} = \begin{cases} \min\left(1.0, \frac{\text{num\_graded\_submissions}}{\text{due\_course\_assessments}}\right), & \text{due\_course\_assessments} > 0 \\ 0.0, & \text{due\_course\_assessments} = 0 \end{cases}$$
  đảm bảo $\text{submission\_rate} \in [0, 1]$ tuyệt đối và không còn gán nhầm $1.0$ cho các khóa chưa có bài đến hạn tại mốc cắt sớm (như học phần `GGG_2014B` tại mốc 25% khi bài nộp đầu tiên đến hạn sau ngày cắt).
- **Tỷ lệ nộp bài theo đề cương toàn khóa (`course_progress_submission_rate` - Behavioural Task Completion)**:
  Được chuẩn hóa theo tổng số bài kiểm tra Coursework của toàn bộ học phần (`total_course_assessments`):
  $$\text{course\_progress\_submission\_rate} = \min\left(1.0, \frac{\text{num\_graded\_submissions}}{\max(1, \text{total\_course\_assessments})}\right)$$

> **Cơ chế đồng quy số học tại mốc Toàn khóa 100%**:  
> Ở mốc cuối khóa (100%), toàn bộ các bài kiểm tra Coursework trong đề cương môn học đều đã đến hạn ($\text{due\_course\_assessments} \equiv \text{total\_course\_assessments}$), do đó $\text{submission\_rate} \equiv \text{course\_progress\_submission\_rate}$ đối với mọi sinh viên. Điều này lý giải tại sao tại mốc 100%, hai đặc trưng này có chỉ số tương quan Point-Biserial ($r = -0.812$) và khoảng cách Cohen's $d$ ($2.784$) hoàn toàn trùng khớp. Tuy nhiên, tại các mốc sớm 25% và 50%, `submission_rate` đo lường mức độ tuân thủ hạn nộp trước mắt ($r = -0.531$, Cohen's $d = 1.255$), trong khi `course_progress_submission_rate` đo lường tiến độ hoàn thành đường dài so với toàn bộ chương trình môn học ($r = -0.480$, Cohen's $d = 1.097$). Cả hai bổ trợ thông tin quan trọng cho nhau trong mô hình dự báo sớm.

Biểu đồ minh họa: [reports/figures/23_assessment_trajectory_and_weighted_scores.png](file:///c:/Users/mrore/Project_I/reports/figures/23_assessment_trajectory_and_weighted_scores.png)

### 2.4. Nhóm 5.4: Bối cảnh Học tập (Context)
- `studied_credits`: Tải học tập (số tín chỉ sinh viên đăng ký học đồng thời).
- `credit_overload`: Biến cờ nhị phân ($= 1$ nếu $\text{studied\_credits} > 60$). Ngưỡng $60$ tín chỉ được chọn vì đây là mức tải chuẩn hệ bán thời gian (*part-time*) tại The Open University, đồng thời là mode ($51.4\%$, $n=16{,}751$) và trung vị ($Q_1 = \text{median} = 60$) của OULAD ($N=32{,}593$, phân tách $63.1\%$ học mức chuẩn $\le 60$ với $36.9\%$ vượt tải $> 60$); ngay khi vượt mốc $60$ tín chỉ, tỷ lệ `At-Risk` tăng nhảy vọt từ $48.2\%$ lên $60.7\%$ ($+12.5$ điểm \%), trong đó tỷ lệ rút môn (`Withdrawn`) tăng từ $25.4\%$ lên $41.1\%$.
- `num_of_prev_attempts` & `is_repeat_student`: Tiền sử học vụ và cờ học lại ($= 1$ nếu $\text{num\_of\_prev\_attempts} > 0$).

---

## 3. RÀNG BUỘC ZERO TEMPORAL LEAKAGE & QUẢN LÝ COHORT ĐỘNG (T5.5 & T5.6)

### 3.1. Ràng buộc Lát cắt Thời gian Tuyệt đối (Zero Temporal Leakage)
Tại mỗi tỷ lệ thời lượng $c \in \{0.25, 0.50, 0.75, 1.00\}$, ngày cắt của từng khóa học được xác định:
$$T_{\text{cutoff}} = \text{module\_presentation\_length} \times c$$
- **Tương tác VLE**: Tuyệt đối chỉ lấy các bản ghi có $\text{date} \le T_{\text{cutoff}}$. Bộ kiểm thử `test_02_zero_temporal_leakage_vle` xác nhận $100\%$ bản ghi có $\text{last\_click\_day} \le T_{\text{cutoff}}$ ($0$ vi phạm).
- **Bài nộp Assessment**: Chỉ tính các bài nộp có $\text{date\_submitted} \le T_{\text{cutoff}}$. Các bài tập có hạn nộp hoặc ngày nộp sau mốc $T_{\text{cutoff}}$ hoàn toàn vô hình đối với mô hình tại thời điểm dự đoán.

### 3.2. Quản lý 3 Định nghĩa Cohort Động qua các Mốc Snapshot
Nghiên cứu thiết lập và đối sánh 3 định nghĩa tập sinh viên:
1. **Full Cohort ($N = 32,593$, cố định)**: Toàn bộ sinh viên, phục vụ góc nhìn quản trị tuyển sinh và hoạch định nguồn lực chung.
2. **Pre-Course Active Cohort ($N = 29,915$, cố định)**: Loại bỏ $2,678$ sinh viên đã rút trước ngày khai giảng ($82.6\%$ có 0 click VLE).
3. **Dynamic Snapshot Active Cohort (Thu hẹp tự nhiên theo thời gian)**:
   Tại thời điểm dự đoán $T_{\text{cutoff}}$, nhà trường chỉ cần cảnh báo những sinh viên **còn đang theo học tại thời điểm đó**. Những sinh viên đã chính thức nộp đơn xin rút môn trước mốc $T_{\text{cutoff}}$ (`date_unregistration <= cutoff_day`) đã được hệ thống đào tạo ghi nhận và không cần mô hình AI dự báo nữa.

| Chỉ số Cohort & Thời điểm | Mốc 25% ($T \approx 60-67$ ngày) | Mốc 50% ($T \approx 120-134$ ngày) | Mốc 75% ($T \approx 180-201$ ngày) | Mốc 100% (Cuối khóa) |
|---|:---:|:---:|:---:|:---:|
| **Quy mô Dynamic Active Cohort ($N$)** | **$26,248$** | **$24,601$** | **$23,159$** | **$22,522$** |
| Số sinh viên đã chính thức rút trước mốc cắt | $6,345$ ($19.47\%$) | $7,992$ ($24.52\%$) | $9,434$ ($28.94\%$) | $10,071$ ($30.90\%$) |
| Tỷ lệ At-Risk thực tế trong Active Cohort | **$41.39\%$** | **$37.46\%$** | **$33.57\%$** | **$31.69\%$** |
| Số ca Fail tương lai cần phát hiện (*) | $7,044$ | $7,044$ | $7,043$ | $7,043$ |
| Số ca Withdrawn tiếp tục rút sau mốc cắt | $3,819$ | $2,172$ | $731$ | $94$ |
| Mean Total Clicks (Not At-Risk vs At-Risk) | $755.6$ vs $290.5$ | $1,175.5$ vs $366.4$ | $1,670.1$ vs $419.1$ | $2,068.2$ vs $452.4$ |
| Mean Earned Weight (Not At-Risk vs At-Risk) | $15.61\%$ vs $6.42\%$ | $36.84\%$ vs $10.99\%$ | $57.90\%$ vs $13.57\%$ | $65.57\%$ vs $14.33\%$ |

> (*) **Giải trình thực chứng hiện tượng dữ liệu**:  
> Số ca Fail trong Dynamic Active Cohort giảm đúng 1 ca từ $7,044$ (mốc 50%) xuống $7,043$ (mốc 75%). Phân tích đối soát dữ liệu gốc OULAD (`studentInfo.csv` và `studentRegistration.csv`) xác nhận: trong số 32,593 bản ghi có 9 sinh viên đã nộp đơn hủy môn (`date_unregistration` khác null) nhưng kết quả cuối kỳ vẫn được ghi nhận là `Fail` (thay vì `Withdrawn`). Trong đó, đúng 1 sinh viên (Mã SV `554243`, học phần `BBB_2013J`) rút môn vào ngày thứ $166$ — thời điểm nằm giữa mốc 50% ($T_{\text{cutoff}} = 134$ ngày) và 75% ($T_{\text{cutoff}} = 201$ ngày). Tại mốc 75%, sinh viên này đã chính thức rút môn nên theo đúng định nghĩa Dynamic Active Cohort (`date_unregistration > cutoff_day`), sinh viên này được lọc ra khỏi nhóm còn đang học, khiến số ca Fail giảm chính xác 1 trường hợp.

Biểu đồ minh họa: [reports/figures/24_snapshot_progression_25_50_75_100.png](file:///c:/Users/mrore/Project_I/reports/figures/24_snapshot_progression_25_50_75_100.png)

> ### Ý nghĩa và Nhận xét Biểu đồ Tiến triển Hiệu năng (Test ROC-AUC)
> Chỉ số **ROC-AUC** đo xác suất mô hình xếp hạng đúng sinh viên *At-Risk* có rủi ro cao hơn sinh viên *Not At-Risk* ($0.5$: ngẫu nhiên; $> 0.8$: tốt; $> 0.9$: xuất sắc). Biểu đồ trên cho thấy:
> - **Biểu đồ (A) -- Hiệu quả của Bộ đặc trưng Tuần 5**: Năng lực dự báo tăng mạnh theo lượng dữ liệu tích lũy từ mốc $25\%$ đến $100\%$ (tăng mạnh nhất ở giai đoạn $25\% \rightarrow 50\%$). Trên cả 4 mốc và cả 2 thuật toán, **Bộ mở rộng Tuần 5** luôn vượt trên **Bộ cơ sở Tuần 3--4**, khẳng định giá trị thực chất của các đặc trưng SEDL mới.
> - **Biểu đồ (B) -- Độ khó thực tế giữa 3 Cohort**: `Full Cohort` có AUC cao nhất do bao gồm nhiều sinh viên đã rút môn sớm ($0$ click, $0$ điểm -- rất dễ đoán). Khi lọc bỏ người đã rút môn để chỉ xét nhóm đang học thực tế cần giảng viên can thiệp (`Dynamic Snapshot Active`), bài toán khó hơn nhưng mô hình vẫn đạt hiệu năng cao ($\text{AUC} = 0.8411$ tại $25\%$ và tăng lên $0.9561$ tại $100\%$).

---

## 4. PHÂN TÍCH TẦM QUAN TRỌNG ĐẶC TRƯNG (FEATURE IMPORTANCE RANKING - T5.7)

Để đánh giá khách quan sức mạnh dự báo của từng đặc trưng mà không bị thiên lệch bởi giả định tuyến tính đơn thuần, nghiên cứu kết hợp hai thước đo trọng tâm bên cạnh tương quan Point-Biserial $r$ và cỡ hiệu ứng Cohen's $d$:
- **Thông tin tương hỗ (Mutual Information -- `Mutual Info`)**: Là thước đo lý thuyết thông tin định lượng mức độ giảm độ bất định (entropy) của nhãn mục tiêu $Y$ (`at_risk`) khi biết giá trị đặc trưng $X$:
  $$I(X; Y) = \iint p(x, y) \ln\left(\frac{p(x, y)}{p(x)p(y)}\right) dx\,dy \ge 0$$
  `Mutual Info` bằng $0$ khi $X$ và $Y$ hoàn toàn độc lập thống kê; giá trị càng lớn chứng tỏ đặc trưng càng chứa nhiều thông tin phân tách nhãn. Khác với hệ số tương quan tuyến tính $r$, `Mutual Info` nắm bắt được **mọi mối quan hệ phụ thuộc phi tuyến và đơn biến** mà không phụ thuộc vào mô hình học máy cụ thể.
- **Độ quan trọng Gini của Rừng ngẫu nhiên (Random Forest Gini Importance -- `RF Gini` / Mean Decrease in Impurity)**: Đo lường tổng mức giảm độ tạp chất Gini ($\Delta \text{Gini}$) có trọng số theo tỷ lệ mẫu tại mọi nút phân nhánh sử dụng đặc trưng $X$, tính trung bình trên toàn bộ các cây quyết định trong rừng và chuẩn hóa để tổng trọng số của tất cả đặc trưng bằng $1.0$. Chỉ số `RF Gini` phản ánh **quyền lực phân nhánh thực tế trong không gian đa biến**, giúp nhận diện các đặc trưng đóng vai trò trụ cột khi kết hợp tương tác chéo với các biến khác.

Biểu đồ minh họa: [reports/figures/25_preliminary_feature_importance_ranking.png](file:///c:/Users/mrore/Project_I/reports/figures/25_preliminary_feature_importance_ranking.png)

Kết hợp đa chỉ số thống kê (Tương quan Point-Biserial $r$, Khoảng cách Cohen's $d$, Thông tin tương hỗ Mutual Information và Tầm quan trọng Random Forest Gini/Permutation):

### 4.1. Top 10 Đặc trưng Hàng đầu tại Mốc 25% (Cảnh báo sớm Thời gian thực)

| Hạng | Tên Đặc trưng | Nhóm / SEDL | Point-Bis. $r$ | Cohen's $d$ | Mutual Info | RF Gini |
|---:|---|---|---:|---:|---:|---:|
| 1 | `weighted_avg_score` | 5.3 / Cognitive (Performance) | $-0.380$ | $0.837$ | $0.208$ | $0.0756$ |
| 2 | `max_score` | 5.3 / Cognitive (Performance) | $-0.372$ | $0.818$ | $0.194$ | $0.0730$ |
| 3 | `avg_score` | 5.3 / Cognitive (Performance) | $-0.363$ | $0.793$ | $0.199$ | $0.0649$ |
| 4 | `course_progress_submission_rate` | 5.3 / Behavioural (Task Completion) | $-0.500$ | $1.156$ | $0.204$ | $0.0552$ |
| 5 | `min_score` | 5.3 / Cognitive (Performance) | $-0.292$ | $0.623$ | $0.199$ | $0.0478$ |
| 6 | `earned_weight_score` | 5.3 / Cognitive (Achievement) | $-0.486$ | $1.114$ | $0.163$ | $0.0427$ |
| 7 | `tma1_score` | 5.3 / Cognitive (Early Signal) | $-0.240$ | $0.508$ | $0.179$ | $0.0415$ |
| 8 | `submission_rate` | 5.3 / Behavioural (Task Completion) | $-0.526$ | $1.238$ | $0.164$ | $0.0404$ |
| 9 | `active_span_days` | 5.1 / Behavioural | $-0.512$ | $1.195$ | $0.161$ | $0.0365$ |
| 10 | `active_days_ratio` | 5.1 / Behavioural | $-0.479$ | $1.092$ | $0.165$ | $0.0308$ |

### 4.2. Top 10 Đặc trưng Hàng đầu tại Mốc 50% (Giữa khóa)

| Hạng | Tên Đặc trưng | Nhóm / SEDL | Point-Bis. $r$ | Cohen's $d$ | Mutual Info | RF Gini |
|---:|---|---|---:|---:|---:|---:|
| 1 | `active_span_days` | 5.1 / Behavioural | $-0.640$ | $1.666$ | $0.269$ | $0.0951$ |
| 2 | `earned_weight_score` | 5.3 / Cognitive (Achievement) | $-0.626$ | $1.607$ | $0.251$ | $0.0834$ |
| 3 | `submission_rate` | 5.3 / Behavioural (Task Completion) | $-0.672$ | $1.815$ | $0.300$ | $0.0761$ |
| 4 | `course_progress_submission_rate` | 5.3 / Behavioural (Task Completion) | $-0.642$ | $1.676$ | $0.306$ | $0.0713$ |
| 5 | `num_submissions_raw` | 5.3 / Behavioural (Task Completion) | $-0.584$ | $1.443$ | $0.252$ | $0.0628$ |
| 6 | `weighted_avg_score` | 5.3 / Cognitive (Performance) | $-0.430$ | $0.970$ | $0.266$ | $0.0532$ |
| 7 | `num_submissions` | 5.3 / Behavioural (Task Completion) | $-0.585$ | $1.446$ | $0.254$ | $0.0466$ |
| 8 | `score_std` | 5.3 / Cognitive (Consistency) | $-0.252$ | $0.523$ | $0.249$ | $0.0406$ |
| 9 | `max_score` | 5.3 / Cognitive (Performance) | $-0.442$ | $1.005$ | $0.240$ | $0.0376$ |
| 10 | `avg_score` | 5.3 / Cognitive (Performance) | $-0.419$ | $0.940$ | $0.256$ | $0.0321$ |

### 4.3. Top 10 Đặc trưng Hàng đầu tại Mốc 75% (Tiền cuối khóa)

| Hạng | Tên Đặc trưng | Nhóm / SEDL | Point-Bis. $r$ | Cohen's $d$ | Mutual Info | RF Gini |
|---:|---|---|---:|---:|---:|---:|
| 1 | `earned_weight_score` | 5.3 / Cognitive (Achievement) | $-0.705$ | $1.990$ | $0.330$ | $0.1145$ |
| 2 | `active_span_days` | 5.1 / Behavioural | $-0.725$ | $2.111$ | $0.371$ | $0.1125$ |
| 3 | `submission_rate` | 5.3 / Behavioural (Task Completion) | $-0.750$ | $2.270$ | $0.388$ | $0.0966$ |
| 4 | `course_progress_submission_rate` | 5.3 / Behavioural (Task Completion) | $-0.748$ | $2.258$ | $0.389$ | $0.0955$ |
| 5 | `num_submissions_raw` | 5.3 / Behavioural (Task Completion) | $-0.667$ | $1.795$ | $0.334$ | $0.0660$ |
| 6 | `num_submissions` | 5.3 / Behavioural (Task Completion) | $-0.668$ | $1.798$ | $0.336$ | $0.0526$ |
| 7 | `active_days_ratio` | 5.1 / Behavioural | $-0.604$ | $1.517$ | $0.287$ | $0.0404$ |
| 8 | `weighted_avg_score` | 5.3 / Cognitive (Performance) | $-0.437$ | $0.991$ | $0.295$ | $0.0341$ |
| 9 | `active_days_in_course` | 5.1 / Behavioural | $-0.606$ | $1.527$ | $0.270$ | $0.0306$ |
| 10 | `score_std` | 5.3 / Cognitive (Consistency) | $-0.274$ | $0.570$ | $0.307$ | $0.0268$ |

### 4.4. Top 10 Đặc trưng Hàng đầu tại Mốc 100% (Toàn khóa)

| Hạng | Tên Đặc trưng | Nhóm / SEDL | Point-Bis. $r$ | Cohen's $d$ | Mutual Info | RF Gini |
|---:|---|---|---:|---:|---:|---:|
| 1 | `course_progress_submission_rate` | 5.3 / Behavioural (Task Completion) | $-0.812$ | $2.784$ | $0.448$ | $0.1383$ |
| 2 | `active_span_days` | 5.1 / Behavioural | $-0.777$ | $2.470$ | $0.424$ | $0.1259$ |
| 3 | `earned_weight_score` | 5.3 / Cognitive (Achievement) | $-0.739$ | $2.197$ | $0.373$ | $0.1085$ |
| 4 | `submission_rate` | 5.3 / Behavioural (Task Completion) | $-0.812$ | $2.784$ | $0.446$ | $0.0858$ |
| 5 | `num_submissions_raw` | 5.3 / Behavioural (Task Completion) | $-0.700$ | $1.961$ | $0.365$ | $0.0624$ |
| 6 | `num_submissions` | 5.3 / Behavioural (Task Completion) | $-0.700$ | $1.965$ | $0.365$ | $0.0512$ |
| 7 | `active_days_ratio` | 5.1 / Behavioural | $-0.633$ | $1.636$ | $0.313$ | $0.0412$ |
| 8 | `active_days_in_course` | 5.1 / Behavioural | $-0.635$ | $1.648$ | $0.303$ | $0.0393$ |
| 9 | `max_score` | 5.3 / Cognitive (Performance) | $-0.487$ | $1.136$ | $0.264$ | $0.0285$ |
| 10 | `weighted_avg_score` | 5.3 / Cognitive (Performance) | $-0.436$ | $0.988$ | $0.302$ | $0.0276$ |

### 4.5. Phân bổ Tầm quan trọng theo 4 Nhóm Đặc trưng qua 4 Lát cắt
| Mốc Snapshot | 5.1 Click-based | 5.2 Activity-based | 5.3 Assessment-based | 5.4 Demographics & Context |
|:---:|---:|---:|---:|---:|
| **25%** | $16.05\%$ | $15.51\%$ | **$60.73\%$** | $5.22\%$ |
| **50%** | $20.89\%$ | $11.53\%$ | **$63.21\%$** | $2.88\%$ |
| **75%** | $24.98\%$ | $9.66\%$ | **$62.35\%$** | $1.96\%$ |
| **100%** | $27.70\%$ | $8.79\%$ | **$61.19\%$** | $1.46\%$ |

*(Lưu ý phương pháp luận: Dữ liệu log máy chủ LMS không đo lường trực tiếp trạng thái Cảm xúc Emotional/Affective do thiếu vắng khảo sát tự khai báo thời gian thực)*.

---

## 5. ĐỐI SÁNH THỰC NGHIỆM ĐỊNH LƯỢNG MÔ HÌNH HỌC MÁY (T5.8)

Nghiên cứu đã thực thi **92 cấu hình thực nghiệm độc lập** trên tập Test, so sánh trực tiếp giữa:
- **Bộ đặc trưng cơ sở Tuần 3-4** ($64$ biến mã hóa) vs **Bộ đặc trưng mở rộng Tuần 5** ($76$ đặc trưng danh mục, $98$ biến mã hóa sau One-Hot bao gồm `activity_diversity`, `activity_entropy`, `earned_weight_score`, `weighted_avg_score`, `click_cv`, `active_span_days`...).
- **Chiến lược chia tập**: `Stratified Random Split` vs `Group-Stratified Split` theo `id_student` (Triệt tiêu 100% rò rỉ $3,538$ sinh viên đa môn).

### 5.1. Kết quả trên Full Cohort ($N = 32,593$) - Group-Stratified Split:

| Mốc Snapshot | Thuật toán | Bộ Đặc trưng | Test Accuracy | Bal-Acc | Test Precision | Test Recall (At-Risk) | Test F1-Score | Test ROC-AUC |
|:---:|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **25%** | Logistic Regression | Tuần 3-4 Cơ sở | $0.8022$ | $0.8049$ | $0.8520$ | $0.7567$ | $0.8016$ | $0.8873$ |
| **25%** | Logistic Regression | **Tuần 5 Mở rộng** | **$0.8166$** | **$0.8189$** | **$0.8622$** | **$0.7766$** | **$0.8172$** | **$0.8947$** |
| **25%** | Random Forest | Tuần 3-4 Cơ sở | $0.8082$ | $0.8115$ | $0.8672$ | $0.7518$ | $0.8054$ | $0.8880$ |
| **25%** | Random Forest | **Tuần 5 Mở rộng** | **$0.8157$** | **$0.8190$** | **$0.8738$** | **$0.7608$** | **$0.8134$** | **$0.8911$** |
| **50%** | Logistic Regression | Tuần 3-4 Cơ sở | $0.8690$ | $0.8710$ | $0.9088$ | $0.8356$ | $0.8707$ | $0.9382$ |
| **50%** | Logistic Regression | **Tuần 5 Mở rộng** | **$0.8675$** | **$0.8692$** | **$0.9032$** | **$0.8389$** | **$0.8699$** | **$0.9435$** |
| **50%** | Random Forest | Tuần 3-4 Cơ sở | $0.8677$ | $0.8702$ | $0.9152$ | $0.8259$ | $0.8683$ | $0.9373$ |
| **50%** | Random Forest | **Tuần 5 Mở rộng** | **$0.8795$** | **$0.8818$** | **$0.9236$** | **$0.8413$** | **$0.8806$** | **$0.9431$** |
| **75%** | Logistic Regression | Tuần 3-4 Cơ sở | $0.9021$ | $0.9038$ | $0.9371$ | $0.8731$ | $0.9040$ | $0.9654$ |
| **75%** | Logistic Regression | **Tuần 5 Mở rộng** | **$0.9149$** | **$0.9164$** | **$0.9448$** | **$0.8910$** | **$0.9171$** | **$0.9702$** |
| **75%** | Random Forest | Tuần 3-4 Cơ sở | $0.9070$ | $0.9091$ | $0.9482$ | $0.8714$ | $0.9082$ | $0.9673$ |
| **75%** | Random Forest | **Tuần 5 Mở rộng** | **$0.9184$** | **$0.9204$** | **$0.9581$** | **$0.8841$** | **$0.9196$** | **$0.9719$** |
| **100%** | Logistic Regression | Tuần 3-4 Cơ sở | $0.9214$ | $0.9229$ | $0.9520$ | $0.8963$ | $0.9233$ | $0.9766$ |
| **100%** | Logistic Regression | **Tuần 5 Mở rộng** | **$0.9341$** | **$0.9354$** | **$0.9618$** | **$0.9113$** | **$0.9359$** | **$0.9809$** |
| **100%** | Random Forest | Tuần 3-4 Cơ sở | $0.9244$ | $0.9264$ | $0.9631$ | $0.8910$ | $0.9256$ | $0.9781$ |
| **100%** | Random Forest | **Tuần 5 Mở rộng** | **$0.9373$** | **$0.9394$** | **$0.9771$** | **$0.9024$** | **$0.9382$** | **$0.9826$** |

### 5.2. Kết quả trên Dynamic Snapshot Active Cohort - Group-Stratified Split:

Khi loại bỏ các sinh viên đã chính thức hủy môn trước thời điểm cắt (chỉ đánh giá trên nhóm sinh viên còn đang thực tế theo học tại thời điểm quan sát):

| Mốc Snapshot | Thuật toán | Bộ Đặc trưng | Test Accuracy | Bal-Acc | Test Precision | Test Recall (At-Risk) | Test F1-Score | Test ROC-AUC |
|:---:|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **25%** | Logistic Regression | Tuần 3-4 Cơ sở | $0.7715$ | $0.7494$ | $0.7818$ | $0.6211$ | $0.6923$ | $0.8372$ |
| **25%** | Logistic Regression | **Tuần 5 Mở rộng** | **$0.7816$** | **$0.7608$** | **$0.7925$** | **$0.6398$** | **$0.7080$** | **$0.8469$** |
| **25%** | Random Forest | Tuần 3-4 Cơ sở | $0.7712$ | $0.7486$ | $0.7840$ | $0.6173$ | $0.6907$ | $0.8410$ |
| **25%** | Random Forest | **Tuần 5 Mở rộng** | **$0.7731$** | **$0.7500$** | **$0.7894$** | **$0.6160$** | **$0.6920$** | **$0.8422$** |
| **50%** | Logistic Regression | Tuần 3-4 Cơ sở | $0.8256$ | $0.7974$ | $0.8200$ | $0.6849$ | $0.7464$ | $0.8899$ |
| **50%** | Logistic Regression | **Tuần 5 Mở rộng** | **$0.8367$** | **$0.8086$** | **$0.8405$** | **$0.6963$** | **$0.7616$** | **$0.9009$** |
| **50%** | Random Forest | Tuần 3-4 Cơ sở | $0.8253$ | $0.7947$ | $0.8288$ | $0.6727$ | $0.7427$ | $0.8875$ |
| **50%** | Random Forest | **Tuần 5 Mở rộng** | **$0.8344$** | **$0.8038$** | **$0.8464$** | **$0.6819$** | **$0.7553$** | **$0.8935$** |
| **75%** | Logistic Regression | Tuần 3-4 Cơ sở | $0.8749$ | $0.8359$ | $0.8885$ | $0.7174$ | $0.7938$ | $0.9310$ |
| **75%** | Logistic Regression | **Tuần 5 Mở rộng** | **$0.8827$** | **$0.8488$** | **$0.8875$** | **$0.7453$** | **$0.8102$** | **$0.9395$** |
| **75%** | Random Forest | Tuần 3-4 Cơ sở | $0.8707$ | $0.8283$ | $0.8921$ | $0.6994$ | $0.7841$ | $0.9297$ |
| **75%** | Random Forest | **Tuần 5 Mở rộng** | **$0.8855$** | **$0.8470$** | **$0.9112$** | **$0.7300$** | **$0.8106$** | **$0.9379$** |
| **100%** | Logistic Regression | Tuần 3-4 Cơ sở | $0.8946$ | $0.8561$ | $0.9001$ | $0.7510$ | $0.8188$ | $0.9475$ |
| **100%** | Logistic Regression | **Tuần 5 Mở rộng** | **$0.9055$** | **$0.8694$** | **$0.9182$** | **$0.7706$** | **$0.8380$** | **$0.9548$** |
| **100%** | Random Forest | Tuần 3-4 Cơ sở | $0.8959$ | $0.8515$ | $0.9255$ | $0.7304$ | $0.8164$ | $0.9491$ |
| **100%** | Random Forest | **Tuần 5 Mở rộng** | **$0.9064$** | **$0.8653$** | **$0.9400$** | **$0.7529$** | **$0.8361$** | **$0.9568$** |

> ### Đánh giá Khách quan Tiêu chuẩn Nghiệm thu Câu hỏi Nghiên cứu RQ2
> Đối chiếu kết quả thực nghiệm giữa hai góc nhìn quản trị đào tạo và nghiệp vụ lớp học trực tiếp:
> 1. **Trên Full Cohort ($N = 32,593$)**: Với bài toán giám sát vĩ mô của nhà trường (tính cả người học bỏ cuộc sớm trước ngày 60), tại mốc Cảnh báo sớm 25% thời lượng, mô hình với bộ đặc trưng Tuần 5 đạt **Test Recall = 76.08%** (Random Forest) và **Test Recall = 77.66%** (Logistic Regression), cùng **Test ROC-AUC $\approx$ 0.891 - 0.895**. Trên phương diện giám sát toàn thể, kết quả này **đáp ứng vững chắc tiêu chuẩn thành công $\text{Recall} \ge 75\%$** của **RQ2**.
> 2. **Trên Dynamic Snapshot Active Cohort ($N = 26,248$ tại 25%)**: Với nghiệp vụ sư phạm trực tiếp (chỉ theo dõi sinh viên còn đang học tại thời điểm cảnh báo để can thiệp), bài toán có độ khó học thuật cao hơn rõ rệt. Nghiên cứu ghi nhận tiến trình Recall tăng dần theo lượng thông tin tích lũy: từ **$61.60\%$** (mốc 25%) $\to$ **$68.19\%$** (mốc 50%) $\to$ **$73.00\%$** (mốc 75%) $\to$ **$75.29\%$** (mốc 100%) với Random Forest (và $63.98\% \to 69.63\% \to 74.53\% \to 77.06\%$ với Logistic Regression).
> 3. **Bản chất Sư phạm & Định hướng Tuần 6**: Tại mốc 25% khóa học, các sinh viên đang theo học có tần suất tương tác click ban đầu tương đối đồng nhất và mới chỉ hoàn thành 0–1 bài TMA đầu tiên, khiến tín hiệu suy giảm động lực của nhóm rớt môn về sau còn tiềm ẩn. Đây là thách thức nghiên cứu thực tiễn, tạo động lực cốt lõi để Tuần 6 tập trung khai phá **Đặc trưng Chuỗi thời gian (độ dốc suy giảm click, số ngày không hoạt động liên tiếp)** và **Đặc trưng Tính Quy luật học tập** nhằm bứt phá Recall của nhóm Active tại mốc 25% vượt ngưỡng $\ge 75\%$.

---

## 6. KẾT QUẢ BỘ KIỂM THỬ ĐỘC LẬP (TEST SUITE VERIFICATION)
Tích hợp tại Mục 5 trong [`notebooks/04_feature_engineering.ipynb`](file:///c:/Users/mrore/Project_I/notebooks/04_feature_engineering.ipynb)  
Toàn bộ **18/18 unit tests** (12 tests nền Tuần 5 + 6 tests mở rộng Tuần 6, gồm kiểm thử `is_banked` & `GGG_2014B` không rò rỉ) đã chạy thành công tuyệt đối ($100\%$ Passed):

```text
Ran 18 tests in 40.327s
OK
```

1. `test_01_snapshot_files_and_row_counts`: Xác nhận 4 file snapshot đều có đủ $32,593$ dòng và $28,785$ sinh viên duy nhất. (PASSED)
2. `test_02_zero_temporal_leakage_vle`: Xác nhận $0$ bản ghi có $\text{last\_click\_day} > T_{\text{cutoff}}$. (PASSED)
3. `test_03_zero_temporal_leakage_assessments`: Xác nhận chỉ có bài nộp $\le T_{\text{cutoff}}$ được tính. (PASSED)
4. `test_04_exam_strictly_excluded`: Xác nhận 24 bài thi cuối kỳ `Exam` bị loại bỏ $100\%$ khỏi feature đầu vào. (PASSED)
5. `test_05_monotonic_cumulative_features`: Xác nhận tính đơn điệu tăng không giảm ($25\% \le 50\% \le 75\% \le 100\%$) của `total_clicks`, `active_days`, `num_submissions`, `earned_weight_score`. (PASSED)
6. `test_06_activity_types_and_ratios_sum_to_one`: Xác nhận đủ 20 loại activity_type và tổng tỷ trọng bằng $1.0$ khi $\text{total\_clicks} > 0$. (PASSED)
7. `test_07_shannon_entropy_and_diversity_bounds`: Kiểm tra $0 \le \text{activity\_diversity} \le 20$ và $0 \le \text{activity\_entropy} \le \ln(20)$. (PASSED)
8. `test_08_submission_rate_and_weighted_score_invariants`: Kiểm tra $\text{submission\_rate} \in [0, 1]$ và $\min \le \text{weighted\_avg} \le \max$. (PASSED)
9. `test_09_cohort_filtering_definitions`: Xác nhận quy mô 3 định nghĩa cohort khớp số liệu toán học. (PASSED)
10. `test_10_ml_matrix_zero_nan_inf_and_leakage_free`: Xác nhận ma trận học máy sạch $100\%$ NaN/Inf và không rò rỉ thống kê. (PASSED)
11. `test_11_group_stratified_split_zero_overlap`: Xác nhận $0$ sinh viên trùng lặp giữa Train và Test khi chia nhóm. (PASSED)
12. `test_12_catalog_and_metrics_artifacts_exist`: Xác nhận tính toàn vẹn của catalog $76$ đặc trưng và file metrics JSON. (PASSED)

---

## 7. DANH MỤC SẢN PHẨM BÀN GIAO TUẦN 5 (DELIVERABLES)

- [x] **Jupyter Notebook Thực nghiệm Tự chủ Toàn diện (bao gồm lớp `OULADFeatureEngineer`, benchmark & 18/18 Unit Tests PASSED)**: [`notebooks/04_feature_engineering.ipynb`](file:///c:/Users/mrore/Project_I/notebooks/04_feature_engineering.ipynb).
- [x] **4 Ma trận Đặc trưng Snapshot Đã Lưu**:
  - `data/processed/week5_6_snapshots/features_snapshot_25pct.csv` ($32,593 \times 113$ cột đầy đủ Tuần 5–6; chuẩn hóa 76 đặc trưng Tuần 5)
  - `data/processed/week5_6_snapshots/features_snapshot_50pct.csv` ($32,593 \times 113$ cột)
  - `data/processed/week5_6_snapshots/features_snapshot_75pct.csv` ($32,593 \times 113$ cột)
  - `data/processed/week5_6_snapshots/features_snapshot_100pct.csv` ($32,593 \times 113$ cột)
- [x] **Từ điển Danh mục & Độ quan trọng Đặc trưng**:
  - `data/processed/week5_feature_engineering/feature_catalog_week5.csv` (Mô tả chi tiết 76 đặc trưng kèm công thức và chỉ số thống kê).
  - [`data/processed/week5_feature_engineering/feature_importance_week5.json`](file:///c:/Users/mrore/Project_I/data/processed/week5_feature_engineering/feature_importance_week5.json) & [`data/processed/week5_feature_engineering/week5_experiment_metrics.json`](file:///c:/Users/mrore/Project_I/data/processed/week5_feature_engineering/week5_experiment_metrics.json) (92 thực nghiệm mô hình).
- [x] **5 Biểu đồ Báo cáo Độ nét cao (300 DPI)**:
  - `reports/figures/21_feature_engineering_taxonomy_and_distributions.png`
  - `reports/figures/22_activity_diversity_and_entropy_analysis.png`
  - `reports/figures/23_assessment_trajectory_and_weighted_scores.png`
  - `reports/figures/24_snapshot_progression_25_50_75_100.png`
  - `reports/figures/25_preliminary_feature_importance_ranking.png`
- [x] **Tài liệu Báo cáo Khoa học (LaTeX / PDF)**: [`báo_cáo/ProjectI_W5_Report.tex`](file:///c:/Users/mrore/Project_I/báo_cáo/ProjectI_W5_Report.tex) và [`báo_cáo/ProjectI_W5_Report.pdf`](file:///c:/Users/mrore/Project_I/báo_cáo/ProjectI_W5_Report.pdf).

# BÁO CÁO KỸ THUẬT TUẦN 6: ĐẶC TRƯNG NÂNG CAO (TEMPORAL, REGULARITY, TRAJECTORY) & HỆ THỐNG CẢNH BÁO SỚM (EARLY WARNING)

**Dự án:** Học máy dự báo Sinh viên có Nguy cơ Bỏ học / Trượt môn (OULAD Learning Analytics)  
**Giai đoạn:** Tuần 6 — Feature Engineering Nâng cao & Tối ưu Ngưỡng Cảnh báo Sớm  
**Mã nguồn chính:** [`notebooks/04_feature_engineering.ipynb`](file:///c:/Users/mrore/Project_I/notebooks/04_feature_engineering.ipynb) (lớp `OULADFeatureEngineer` & pipeline Tuần 5–6 tự chủ 100%)  
**Kiểm thử tự động:** Tích hợp trong [`notebooks/04_feature_engineering.ipynb`](file:///c:/Users/mrore/Project_I/notebooks/04_feature_engineering.ipynb) (**18/18 PASSED**)

---

## 1. Tóm tắt Kết quả Đạt được (Executive Summary)

Tiếp nối hệ sinh thái 76 đặc trưng nền tảng của Tuần 5 (`week5_expanded`, 98 biến mã hóa), Tuần 6 bổ sung **16 đặc trưng động học thời gian, nhịp độ học tập và quỹ đạo điểm số** (nâng danh mục lên **92 đặc trưng** và ma trận đầu vào `week6_advanced` lên **114 biến mã hóa** sau One-Hot + Ordinal + Missing Flags), đồng thời tích hợp **LightGBM** và chiến lược **Cost-Sensitive + Tinh chỉnh ngưỡng $\tau^*$ thuần trên tập Validation (Zero Test Leakage)** cho bài toán **Early Warning**.

Các cột mốc nổi bật được kiểm chứng trên bộ chia `group_stratified` (0 trùng lặp `id_student` giữa Train/Val/Test):

1. **Sức mạnh áp đảo của Đặc trưng Gián đoạn & Động lượng tại Mốc sớm 25%:**
   - Trong danh mục 92 đặc trưng tại lát cắt **25% thời lượng khóa**, nhóm đặc trưng vắng mặt & động lượng vươn lên giữ các vị trí chủ chốt theo Random Forest Gini Importance: **`days_since_last_activity`** (**#4**, `0.0567`), **`clicks_last_2_weeks`** (**#9**, `0.0320`), **`max_inactivity_streak`** (**#10**, `0.0294`), **`consistency_score`** (**#11**, `0.0235`), **`login_regularity`** (**#17**, `0.0199`), **`engagement_decay`** (**#18**, `0.0167`), **`active_weeks`** (**#19**, `0.0157`) — tổng cộng **7 đặc trưng mới Tuần 6 lọt Top 20** ngay từ mốc 25% (và tại mốc 100%, **`max_inactivity_streak`** vươn lên đứng **#1 toàn cục** với `0.1110`).
   - Tổng tỷ trọng Importance của 3 nhóm Tuần 6 (`6.1 Temporal & Decay`, `6.2 Regularity & Burst`, `6.3 Score Trajectory`) đạt **25.58%** ở mốc 25%, **32.91%** ở mốc 50%, đạt đỉnh **36.21%** ở mốc 75% và duy trì **35.89%** ở mốc 100%.

2. **Đột phá Early Warning Recall $\ge 75\%$ trên Cohort `dynamic_active` ngay từ Mốc 25%:**
   - Dưới ngưỡng mặc định ($\tau = 0.50$), mô hình chuẩn (không cân bằng lớp) bị thiên lệch về Precision do tỷ lệ At-Risk ở Cohort `dynamic_active` 25% là `41.39%` (LightGBM chuẩn chỉ đạt Test Recall = `0.6585`).
   - Với **Cost-Sensitive Learning (`class_weight='balanced'`)** kết hợp tinh chỉnh ngưỡng $\tau^*$ **chỉ trên tập Validation** (tối đa $F_1$ sao cho $\text{Recall}_{\text{val}} \ge 0.76$), **`LightGBM (Balanced)`** tại `25%` (`tau* = 0.44`) đạt:
     - **Test Recall = `0.7564`** (tăng **+9.79 điểm %**, vượt mốc mục tiêu $\ge 75\%$; đồng thời `Logistic Regression (Balanced)` đạt `0.7751`, `F1 = 0.7338` và `Random Forest (Balanced)` đạt `0.7861`, `F1 = 0.7249`).
     - **Test F1 = `0.7256`** (vượt mốc đề cương $\ge 0.70$), **Test ROC-AUC = `0.8508`**, **Test PR-AUC = `0.8309`**.
   - Tại mốc `50%` (`tau* = 0.49`): **Test Recall = `0.7646`**, **Test F1 = `0.7752`**, **Test ROC-AUC = `0.9070`**.
   - Tại mốc `75%` (`tau* = 0.53`): **Test Recall = `0.7894`**, **Test F1 = `0.8189`**, **Test ROC-AUC = `0.9430`**.
   - Tại mốc `100%` (`tau* = 0.54`): **Test Recall = `0.8127`**, **Test F1 = `0.8582`**, **Test ROC-AUC = `0.9616`**.

3. **Kiểm soát Rò rỉ Dữ liệu & Kiểm thử Tự động (18/18 PASSED):**
   - Tất cả 16 đặc trưng Tuần 6 tính toán nghiêm ngặt trên cửa sổ thời gian hợp lệ (`0 <= date <= T_cutoff` đối với nhịp trong kỳ và `date <= T_cutoff` đối với điểm/nộp bài), loại bỏ hoàn toàn bài thi cuối kỳ `Exam` và kiểm soát `is_banked == 1`.
   - Đặc biệt xử lý chuẩn xác **`clicks_trend`** (hệ số góc OLS trên các tuần 7 ngày hoàn chỉnh, có thể âm) để **không** bị kẹp `[0, upper]` và `log1p` nhầm trong `prepare_ml_matrices`.
   - Toàn bộ **18/18 unit tests** (12 tests nền Tuần 5 + 6 tests mới Tuần 6) vượt qua 100% trong `40.327s`.

---

## 2. Kiến trúc 16 Đặc trưng Mới Tuần 6 (`week6_advanced`)

Trong phương thức `extract_snapshot_features` của [`notebooks/04_feature_engineering.ipynb`](file:///c:/Users/mrore/Project_I/notebooks/04_feature_engineering.ipynb), sau khi tính xong các đặc trưng Tuần 5 và đồng bộ biến `days_before_start = -date_registration`, pipeline gọi 2 phương thức chuyên biệt: `_add_week6_temporal_regularity_features` và `_add_week6_score_trajectory_features`.

| Nhóm | Tên Đặc trưng | Công thức Toán học (Zero Leakage tại $T = T_{\text{cutoff}}$) | Ý nghĩa Sư phạm & Early Warning | RF Imp (25%) | RF Imp (100%) |
|---|---|---|---|---:|---:|
| **6.1 Temporal & Decay** | `clicks_week_1_to_4` | $\sum_{0 \le t \le \min(27, T)} \text{click}_t$ | Lượng tương tác nền 4 tuần đầu khóa học | `0.0078` | `0.0026` |
| **6.1 Temporal & Decay** | `clicks_last_2_weeks` | $\sum_{T - 14 < t \le T} \text{click}_t$ | Động lượng hoạt động ngay sát mốc dự đoán (**#9 tại 25%**) | `0.0320` | `0.0070` |
| **6.1 Temporal & Decay** | `clicks_trend` | $\beta_{\text{OLS}}(\text{weekly\_clicks}_{0..W_{\text{full}}})$ | Độ dốc tăng/giảm click trên các tuần 7 ngày hoàn chỉnh | `0.0088` | `0.0114` |
| **6.1 Temporal & Decay** | `engagement_decay` | $\min\left(10.0,\; \frac{\text{clicks\_last\_2\_weeks} + 1}{(\text{clicks\_week\_1\_to\_4} / 2) + 1}\right)$ | Tỷ lệ duy trì động lượng cận mốc so với nhịp 2 tuần đầu (Laplace-smoothed) | `0.0167` | `0.0050` |
| **6.1 Temporal & Decay** | `days_since_last_activity` | $T - t_{\text{cuối}}$ trên $[0, T]$ (hoặc $T+1$ nếu chưa click trong kỳ) | Số ngày vắng mặt liên tục trong kỳ tính đến mốc $T$ (**#4 tại 25%**) | **`0.0567`** | **`0.0946`** |
| **6.1 Temporal & Decay** | `inactivity_ratio` | $(\lfloor T \rfloor + 1 - \text{active\_days\_in\_course}) / (\lfloor T \rfloor + 1)$ | Tỷ lệ ngày hoàn toàn vắng bóng trong kỳ chính thức | `0.0085` | `0.0124` |
| **6.1 Temporal & Decay** | `max_inactivity_streak` | $\max_i (\Delta t_{\text{inactive}, i})$ trên $[0, \lfloor T \rfloor]$ | Chuỗi ngày "mất tích" liên tiếp dài nhất (**#1 tại 100%**) | `0.0294` | **`0.1110`** |
| **6.1 Temporal & Decay** | `consistency_score` | $-\sum_{w=0}^{W} p_w \ln(p_w) / \ln(W+1)$ | Shannon Entropy chuẩn hóa độ đều đặn theo tuần $[0,1]$ | `0.0235` | `0.0374` |
| **6.2 Regularity & Burst** | `active_weeks` | $|\{w \in [0, W] : \text{weekly\_click}_w > 0\}|$ | Số tuần thực sự tham gia LMS tính đến mốc cắt | `0.0157` | `0.0278` |
| **6.2 Regularity & Burst** | `login_regularity` | $\text{active\_weeks} / (W + 1)$ | Tỷ lệ tuần có hoạt động trên tổng số tuần đã qua $[0,1]$ | `0.0199` | `0.0318` |
| **6.2 Regularity & Burst** | `weekend_clicks` | $\sum_{t \bmod 7 \in \{5, 6\}} \text{click}_t$ | Tổng lượt click vào ngày nghỉ cuối tuần | `0.0053` | `0.0025` |
| **6.2 Regularity & Burst** | `weekend_ratio` | $\text{weekend\_clicks} / \text{total\_clicks}$ | Tỷ trọng học tập cuối tuần (bổ sung cho SV đi làm) | `0.0062` | `0.0021` |
| **6.2 Regularity & Burst** | `burst_count` | $|\{d : c_d > \bar{c} + 2s_c\}|$ (`active_days >= 3`) | Số ngày học dồn bất thường (cramming spikes) | `0.0016` | `0.0035` |
| **6.2 Regularity & Burst** | `burst_ratio` | $\text{burst\_count} / \text{active\_days}$ | Mức độ phụ thuộc vào các phiên học dồn nén $[0,1]$ | `0.0061` | `0.0038` |
| **6.3 Score Trajectory** | `last_minus_first_score` | $s_{\text{last}} - s_{\text{first}}$ (`0.0` nếu nộp $<2$ bài) | Xu hướng biến thiên điểm giữa bài gần nhất và bài đầu | `0.0087` | `0.0029` |
| **6.3 Score Trajectory** | `score_trend_slope` | $\beta_{\text{OLS}}(s_0, \dots, s_{m-1})$ (`0.0` nếu $m < 2$) | Độ dốc tiến bộ hay sa sút điểm số qua các bài tập | `0.0089` | `0.0031` |

*(Ghi chú kỹ thuật: Trong ma trận `week6_advanced`, biến `days_before_start = -date_registration` được chuẩn hóa từ giá trị trung vị `Train` của `date_registration`, thay thế `date_registration` gốc để giữ nguyên không gian 84 biến số + 3 biến ordinal + 24 cột One-Hot + 3 cờ thiếu dữ liệu = **114 biến mã hóa**, danh mục tổng **92 đặc trưng** tại [`feature_catalog_week6.csv`](file:///c:/Users/mrore/Project_I/data/processed/week6_advanced_features/feature_catalog_week6.csv)).*

### 2.1. Hồ sơ Thống kê và Xếp hạng 16 Đặc trưng Mới qua 4 Lát cắt (`25%`, `50%`, `75%`, `100%`)

#### Mốc 25% (`Full Cohort`)
| Nhóm | Tên Đặc trưng | Point-Bis. $r$ | Cohen's $d$ | Mutual Info | RF Gini | Hạng (/92) |
|---|---|---:|---:|---:|---:|---:|
| 6.1 Temporal | `days_since_last_activity` | +0.532 | -1.259 | 0.183 | **`0.0567`** | **#4** |
| 6.1 Temporal | `clicks_last_2_weeks` | -0.312 | 0.659 | 0.166 | **`0.0320`** | **#9** |
| 6.1 Temporal | `max_inactivity_streak` | +0.529 | -1.250 | 0.176 | **`0.0294`** | **#10** |
| 6.1 Temporal | `consistency_score` | -0.534 | 1.267 | 0.167 | **`0.0235`** | **#11** |
| 6.1 Temporal | `engagement_decay` | -0.054 | 0.109 | 0.146 | **`0.0167`** | **#18** |
| 6.1 Temporal | `clicks_trend` | +0.055 | -0.111 | 0.086 | `0.0088` | #24 |
| 6.1 Temporal | `inactivity_ratio` | +0.479 | -1.092 | 0.162 | `0.0085` | #27 |
| 6.1 Temporal | `clicks_week_1_to_4` | -0.297 | 0.622 | 0.110 | `0.0078` | #29 |
| 6.2 Regularity | `login_regularity` | -0.537 | 1.276 | 0.174 | **`0.0199`** | **#17** |
| 6.2 Regularity | `active_weeks` | -0.541 | 1.289 | 0.181 | **`0.0157`** | **#19** |
| 6.2 Regularity | `weekend_ratio` | -0.125 | 0.253 | 0.089 | `0.0062` | #44 |
| 6.2 Regularity | `burst_ratio` | -0.238 | 0.491 | 0.106 | `0.0061` | #46 |
| 6.2 Regularity | `weekend_clicks` | -0.302 | 0.635 | 0.104 | `0.0053` | #49 |
| 6.2 Regularity | `burst_count` | -0.397 | 0.866 | 0.089 | `0.0016` | #73 |
| 6.3 Trajectory | `score_trend_slope` | -0.081 | 0.163 | 0.097 | `0.0089` | #23 |
| 6.3 Trajectory | `last_minus_first_score` | -0.108 | 0.217 | 0.089 | `0.0087` | #25 |

#### Mốc 50% (`Full Cohort`)
| Nhóm | Tên Đặc trưng | Point-Bis. $r$ | Cohen's $d$ | Mutual Info | RF Gini | Hạng (/92) |
|---|---|---:|---:|---:|---:|---:|
| 6.1 Temporal | `days_since_last_activity` | +0.647 | -1.702 | 0.307 | **`0.0880`** | **#2** |
| 6.1 Temporal | `clicks_last_2_weeks` | -0.408 | 0.895 | 0.277 | **`0.0523`** | **#3** |
| 6.1 Temporal | `max_inactivity_streak` | +0.637 | -1.653 | 0.273 | **`0.0417`** | **#7** |
| 6.1 Temporal | `engagement_decay` | -0.185 | 0.377 | 0.242 | **`0.0226`** | **#15** |
| 6.1 Temporal | `consistency_score` | -0.623 | 1.595 | 0.249 | **`0.0211`** | **#16** |
| 6.1 Temporal | `inactivity_ratio` | +0.548 | -1.313 | 0.220 | **`0.0128`** | **#20** |
| 6.1 Temporal | `clicks_trend` | +0.054 | -0.108 | 0.105 | `0.0095` | #24 |
| 6.1 Temporal | `clicks_week_1_to_4` | -0.297 | 0.622 | 0.110 | `0.0042` | #42 |
| 6.2 Regularity | `login_regularity` | -0.650 | 1.712 | 0.264 | **`0.0320`** | **#10** |
| 6.2 Regularity | `active_weeks` | -0.652 | 1.723 | 0.259 | **`0.0145`** | **#19** |
| 6.2 Regularity | `burst_ratio` | -0.256 | 0.529 | 0.153 | `0.0052` | #32 |
| 6.2 Regularity | `weekend_ratio` | -0.141 | 0.285 | 0.118 | `0.0042` | #40 |
| 6.2 Regularity | `weekend_clicks` | -0.359 | 0.771 | 0.161 | `0.0042` | #43 |
| 6.2 Regularity | `burst_count` | -0.482 | 1.102 | 0.144 | `0.0012` | #73 |
| 6.3 Trajectory | `score_trend_slope` | -0.051 | 0.103 | 0.233 | `0.0079` | #26 |
| 6.3 Trajectory | `last_minus_first_score` | -0.068 | 0.136 | 0.189 | `0.0075` | #29 |

#### Mốc 75% (`Full Cohort`)
| Nhóm | Tên Đặc trưng | Point-Bis. $r$ | Cohen's $d$ | Mutual Info | RF Gini | Hạng (/92) |
|---|---|---:|---:|---:|---:|---:|
| 6.1 Temporal | `days_since_last_activity` | +0.730 | -2.139 | 0.406 | **`0.1046`** | **#2** |
| 6.1 Temporal | `max_inactivity_streak` | +0.721 | -2.084 | 0.377 | **`0.0619`** | **#4** |
| 6.1 Temporal | `clicks_last_2_weeks` | -0.379 | 0.819 | 0.314 | **`0.0430`** | **#7** |
| 6.1 Temporal | `consistency_score` | -0.680 | 1.856 | 0.318 | **`0.0337`** | **#9** |
| 6.1 Temporal | `engagement_decay` | -0.178 | 0.362 | 0.275 | **`0.0180`** | **#16** |
| 6.1 Temporal | `inactivity_ratio` | +0.604 | -1.517 | 0.279 | `0.0107` | #23 |
| 6.1 Temporal | `clicks_trend` | -0.033 | 0.066 | 0.140 | `0.0102` | #24 |
| 6.1 Temporal | `clicks_week_1_to_4` | -0.297 | 0.622 | 0.110 | `0.0034` | #38 |
| 6.2 Regularity | `active_weeks` | -0.729 | 2.133 | 0.334 | **`0.0294`** | **#11** |
| 6.2 Regularity | `login_regularity` | -0.726 | 2.116 | 0.337 | **`0.0239`** | **#13** |
| 6.2 Regularity | `burst_ratio` | -0.260 | 0.539 | 0.203 | `0.0043` | #35 |
| 6.2 Regularity | `burst_count` | -0.552 | 1.327 | 0.208 | `0.0038` | #36 |
| 6.2 Regularity | `weekend_ratio` | -0.143 | 0.289 | 0.131 | `0.0029` | #47 |
| 6.2 Regularity | `weekend_clicks` | -0.405 | 0.888 | 0.199 | `0.0025` | #55 |
| 6.3 Trajectory | `score_trend_slope` | -0.032 | 0.064 | 0.304 | `0.0051` | #29 |
| 6.3 Trajectory | `last_minus_first_score` | -0.063 | 0.127 | 0.192 | `0.0048` | #31 |

#### Mốc 100% (`Full Cohort`)
| Nhóm | Tên Đặc trưng | Point-Bis. $r$ | Cohen's $d$ | Mutual Info | RF Gini | Hạng (/92) |
|---|---|---:|---:|---:|---:|---:|
| 6.1 Temporal | `max_inactivity_streak` | +0.781 | -2.505 | 0.447 | **`0.1110`** | **#1** |
| 6.1 Temporal | `days_since_last_activity` | +0.778 | -2.484 | 0.439 | **`0.0946`** | **#3** |
| 6.1 Temporal | `consistency_score` | -0.709 | 2.014 | 0.364 | **`0.0374`** | **#8** |
| 6.1 Temporal | `inactivity_ratio` | +0.633 | -1.636 | 0.321 | **`0.0124`** | **#19** |
| 6.1 Temporal | `clicks_trend` | +0.012 | -0.024 | 0.130 | **`0.0114`** | **#20** |
| 6.1 Temporal | `clicks_last_2_weeks` | -0.205 | 0.419 | 0.179 | `0.0070` | #24 |
| 6.1 Temporal | `engagement_decay` | +0.186 | -0.379 | 0.132 | `0.0050` | #28 |
| 6.1 Temporal | `clicks_week_1_to_4` | -0.297 | 0.622 | 0.110 | `0.0026` | #40 |
| 6.2 Regularity | `login_regularity` | -0.770 | 2.421 | 0.381 | **`0.0318`** | **#10** |
| 6.2 Regularity | `active_weeks` | -0.773 | 2.437 | 0.373 | **`0.0278`** | **#11** |
| 6.2 Regularity | `burst_ratio` | -0.251 | 0.520 | 0.235 | `0.0038` | #32 |
| 6.2 Regularity | `burst_count` | -0.584 | 1.440 | 0.239 | `0.0035` | #35 |
| 6.2 Regularity | `weekend_clicks` | -0.434 | 0.966 | 0.234 | `0.0025` | #43 |
| 6.2 Regularity | `weekend_ratio` | -0.141 | 0.285 | 0.151 | `0.0021` | #52 |
| 6.3 Trajectory | `score_trend_slope` | -0.022 | 0.044 | 0.332 | `0.0031` | #37 |
| 6.3 Trajectory | `last_minus_first_score` | -0.047 | 0.095 | 0.194 | `0.0029` | #38 |

---

## 3. Phân tích Chuyển biến Đặc trưng qua Thời gian & Tín hiệu Sớm

Trích xuất từ [`week6_experiment_metrics.json`](file:///c:/Users/mrore/Project_I/data/processed/week6_advanced_features/week6_experiment_metrics.json) trên Cohort thực tế **`dynamic_active`** (loại sinh viên đã rút trước/tại mốc cắt):

| Mốc Snapshot | Quy mô `dynamic_active` | Tỷ lệ At-Risk | `days_since_last` (0 vs 1) | `max_inactivity_streak` (0 vs 1) | `consistency_score` (0 vs 1) | `login_regularity` (0 vs 1) | `clicks_trend` (0 vs 1) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **25%** | 26,248 | 41.39% | 3.75 vs **14.75** ngày | 10.60 vs **21.43** ngày | 0.7732 vs **0.5792** | 0.8497 vs **0.6354** | -4.629 vs -3.816 |
| **50%** | 24,601 | 37.46% | 4.01 vs **37.76** ngày | 17.06 vs **47.99** ngày | 0.7818 vs **0.5417** | 0.8053 vs **0.5053** | -2.498 vs -2.336 |
| **75%** | 23,159 | 33.57% | 5.85 vs **74.85** ngày | 19.56 vs **83.32** ngày | 0.7978 vs **0.5063** | 0.8032 vs **0.4190** | -1.079 vs -1.344 |
| **100%** | 22,522 | 31.69% | 14.22 vs **121.23** ngày | 25.12 vs **129.04** ngày | 0.7820 vs **0.4658** | 0.7593 vs **0.3389** | -0.884 vs -0.892 |

**Phát hiện chuyên sâu (Domain Insights):**
- **Tại sao `clicks_trend` âm ở cả nhóm Đạt và cách làm mượt `engagement_decay`?** Nhóm `Distinction`/`Pass` bùng nổ rất mạnh ngay tuần 0–3 (trung bình ~339 clicks ở 4 tuần đầu), nên khi nhịp học trở về mức ổn định, độ dốc tuyệt đối (`clicks/tuần` trên các tuần 7 ngày hoàn chỉnh) âm sâu hơn về mặt trị số (`-4.63` vs `-3.82`). Trong khi đó, tỷ lệ làm mượt Laplace `engagement_decay = min(10.0, (clicks_last_2_weeks + 1) / (clicks_week_1_to_4 / 2 + 1))` so sánh động lượng 2 tuần gần nhất với nhịp trung bình 2 tuần đầu, loại bỏ chia cho 0/đột biến giả và giữ ý nghĩa trực giác theo tiến độ (`r = -0.185` ở 50% và `-0.178` ở 75%).
- **Quy luật Ngưỡng Vắng mặt (`max_inactivity_streak`):** Ở mốc 25% `dynamic_active` (Hình 27D), tỷ lệ At-Risk tăng đơn điệu cực mạnh theo chuỗi ngày vắng mặt: **16.2%** (0–3 ngày) $\rightarrow$ **26.5%** (4–7 ngày) $\rightarrow$ **38.7%** (8–14 ngày) $\rightarrow$ **54.5%** (15–30 ngày) $\rightarrow$ **78.9%** ($>30$ ngày). Chỉ cần sinh viên vắng mặt $>14$ ngày liên tiếp ngay trong 1/4 chặng đường đầu, xác suất rơi vào nhóm nguy cơ đã vượt ngưỡng báo động đỏ $>54\%$.

---

## 4. Kết quả Thực nghiệm Đối sánh Mô hình (`week5_expanded` vs `week6_advanced`)

Tất cả mô hình đều được đánh giá trên tập **Test độc lập** dưới chiến lược **`group_stratified`** (0 trùng lặp sinh viên giữa Train/Val/Test).

### 4.1. Bảng Đối sánh Mô hình Chuẩn ($\tau = 0.50$) trên Cohort `dynamic_active` (Chia 4 Lát cắt)

#### Mốc 25% (`dynamic_active`, $N = 26,248$)
| Thuật toán | Bộ Đặc trưng | Test ROC-AUC | Test PR-AUC | Test F1 | Test Recall | Test Precision | Test Brier |
|---|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | `week5_expanded` (98) | 0.8469 | 0.8256 | 0.7080 | 0.6398 | 0.7925 | 0.1516 |
| Logistic Regression | **`week6_advanced` (114)** | 0.8486 | 0.8288 | 0.7137 | 0.6482 | 0.7940 | 0.1502 |
| Random Forest | `week5_expanded` (98) | 0.8422 | 0.8186 | 0.6920 | 0.6160 | 0.7894 | 0.1552 |
| Random Forest | **`week6_advanced` (114)** | 0.8453 | 0.8254 | 0.6975 | 0.6218 | 0.7942 | 0.1530 |
| Gradient Boosting | `week5_expanded` (98) | 0.8477 | 0.8251 | 0.7085 | 0.6469 | 0.7832 | 0.1519 |
| Gradient Boosting | **`week6_advanced` (114)** | 0.8502 | 0.8305 | 0.7123 | 0.6534 | 0.7830 | 0.1498 |
| LightGBM | `week5_expanded` (98) | 0.8466 | 0.8250 | 0.7096 | 0.6527 | 0.7774 | 0.1524 |
| LightGBM | **`week6_advanced` (114)** | 0.8507 | 0.8312 | 0.7144 | 0.6585 | 0.7807 | 0.1500 |

#### Mốc 50% (`dynamic_active`, $N = 24,601$)
| Thuật toán | Bộ Đặc trưng | Test ROC-AUC | Test PR-AUC | Test F1 | Test Recall | Test Precision | Test Brier |
|---|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | `week5_expanded` (98) | 0.9009 | 0.8741 | 0.7616 | 0.6963 | 0.8405 | 0.1168 |
| Logistic Regression | **`week6_advanced` (114)** | 0.9066 | 0.8810 | 0.7672 | 0.7107 | 0.8335 | 0.1137 |
| Random Forest | `week5_expanded` (98) | 0.8935 | 0.8663 | 0.7553 | 0.6819 | 0.8464 | 0.1203 |
| Random Forest | **`week6_advanced` (114)** | 0.9039 | 0.8780 | 0.7608 | 0.6872 | 0.8522 | 0.1157 |
| Gradient Boosting | `week5_expanded` (98) | 0.9006 | 0.8734 | 0.7581 | 0.6986 | 0.8288 | 0.1176 |
| Gradient Boosting | **`week6_advanced` (114)** | 0.9067 | 0.8802 | 0.7688 | 0.7145 | 0.8320 | 0.1150 |
| LightGBM | `week5_expanded` (98) | 0.8995 | 0.8736 | 0.7611 | 0.7016 | 0.8317 | 0.1175 |
| LightGBM | **`week6_advanced` (114)** | 0.9083 | 0.8827 | 0.7730 | 0.7160 | 0.8397 | 0.1135 |

#### Mốc 75% (`dynamic_active`, $N = 23,159$)
| Thuật toán | Bộ Đặc trưng | Test ROC-AUC | Test PR-AUC | Test F1 | Test Recall | Test Precision | Test Brier |
|---|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | `week5_expanded` (98) | 0.9395 | 0.9166 | 0.8102 | 0.7453 | 0.8875 | 0.0838 |
| Logistic Regression | **`week6_advanced` (114)** | 0.9423 | 0.9198 | 0.8196 | 0.7543 | 0.8972 | 0.0821 |
| Random Forest | `week5_expanded` (98) | 0.9379 | 0.9162 | 0.8106 | 0.7300 | 0.9112 | 0.0843 |
| Random Forest | **`week6_advanced` (114)** | 0.9424 | 0.9211 | 0.8137 | 0.7273 | 0.9234 | 0.0819 |
| Gradient Boosting | `week5_expanded` (98) | 0.9382 | 0.9147 | 0.8113 | 0.7390 | 0.8992 | 0.0847 |
| Gradient Boosting | **`week6_advanced` (114)** | 0.9423 | 0.9194 | 0.8143 | 0.7498 | 0.8909 | 0.0822 |
| LightGBM | `week5_expanded` (98) | 0.9400 | 0.9174 | 0.8122 | 0.7435 | 0.8949 | 0.0834 |
| LightGBM | **`week6_advanced` (114)** | 0.9432 | 0.9213 | 0.8182 | 0.7534 | 0.8952 | 0.0812 |

#### Mốc 100% (`dynamic_active`, $N = 22,522$)
| Thuật toán | Bộ Đặc trưng | Test ROC-AUC | Test PR-AUC | Test F1 | Test Recall | Test Precision | Test Brier |
|---|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | `week5_expanded` (98) | 0.9548 | 0.9330 | 0.8380 | 0.7706 | 0.9182 | 0.0692 |
| Logistic Regression | **`week6_advanced` (114)** | 0.9586 | 0.9392 | 0.8535 | 0.7882 | 0.9306 | 0.0650 |
| Random Forest | `week5_expanded` (98) | 0.9568 | 0.9359 | 0.8361 | 0.7529 | 0.9400 | 0.0681 |
| Random Forest | **`week6_advanced` (114)** | 0.9598 | 0.9398 | 0.8430 | 0.7578 | 0.9496 | 0.0656 |
| Gradient Boosting | `week5_expanded` (98) | 0.9576 | 0.9369 | 0.8417 | 0.7716 | 0.9259 | 0.0671 |
| Gradient Boosting | **`week6_advanced` (114)** | 0.9591 | 0.9402 | 0.8441 | 0.7804 | 0.9192 | 0.0646 |
| LightGBM | `week5_expanded` (98) | 0.9577 | 0.9371 | 0.8446 | 0.7755 | 0.9273 | 0.0673 |
| LightGBM | **`week6_advanced` (114)** | 0.9623 | 0.9434 | 0.8509 | 0.7804 | 0.9354 | 0.0636 |

### 4.2. Hiệu năng Bộ Đặc trưng Tuần 6 (`week6_advanced`, 114 biến) trên `Full Cohort` và `Pre-Course Active` (Chia 4 Lát cắt)

#### Mốc 25%
| Cohort | Thuật toán (`week6_advanced`) | Test ROC-AUC | Test PR-AUC | Test F1 | Test Recall | Test Precision | Test Brier |
|---|---|---:|---:|---:|---:|---:|---:|
| `full` ($N=32,593$) | Logistic Regression | 0.8968 | 0.9237 | 0.8161 | 0.7746 | 0.8623 | 0.1266 |
| `full` ($N=32,593$) | Random Forest | 0.8949 | 0.9227 | 0.8178 | 0.7616 | 0.8830 | 0.1279 |
| `full` ($N=32,593$) | Gradient Boosting | 0.9003 | 0.9265 | 0.8245 | 0.7819 | 0.8721 | 0.1242 |
| `full` ($N=32,593$) | LightGBM | 0.8998 | 0.9264 | 0.8236 | 0.7823 | 0.8693 | 0.1245 |
| `pre_course_active` ($N=29,915$) | Logistic Regression | 0.8742 | 0.8927 | 0.7764 | 0.7148 | 0.8495 | 0.1393 |
| `pre_course_active` ($N=29,915$) | Random Forest | 0.8730 | 0.8909 | 0.7700 | 0.6975 | 0.8593 | 0.1408 |
| `pre_course_active` ($N=29,915$) | Gradient Boosting | 0.8769 | 0.8945 | 0.7806 | 0.7182 | 0.8549 | 0.1380 |
| `pre_course_active` ($N=29,915$) | LightGBM | 0.8760 | 0.8942 | 0.7800 | 0.7240 | 0.8453 | 0.1384 |

#### Mốc 50%
| Cohort | Thuật toán (`week6_advanced`) | Test ROC-AUC | Test PR-AUC | Test F1 | Test Recall | Test Precision | Test Brier |
|---|---|---:|---:|---:|---:|---:|---:|
| `full` ($N=32,593$) | Logistic Regression | 0.9456 | 0.9604 | 0.8753 | 0.8470 | 0.9056 | 0.0891 |
| `full` ($N=32,593$) | Random Forest | 0.9467 | 0.9614 | 0.8783 | 0.8381 | 0.9225 | 0.0877 |
| `full` ($N=32,593$) | Gradient Boosting | 0.9478 | 0.9621 | 0.8802 | 0.8491 | 0.9137 | 0.0871 |
| `full` ($N=32,593$) | LightGBM | 0.9472 | 0.9618 | 0.8792 | 0.8450 | 0.9162 | 0.0878 |
| `pre_course_active` ($N=29,915$) | Logistic Regression | 0.9361 | 0.9454 | 0.8536 | 0.8059 | 0.9073 | 0.0966 |
| `pre_course_active` ($N=29,915$) | Random Forest | 0.9339 | 0.9440 | 0.8499 | 0.7885 | 0.9217 | 0.0973 |
| `pre_course_active` ($N=29,915$) | Gradient Boosting | 0.9352 | 0.9453 | 0.8560 | 0.8030 | 0.9164 | 0.0961 |
| `pre_course_active` ($N=29,915$) | LightGBM | 0.9350 | 0.9452 | 0.8518 | 0.8001 | 0.9106 | 0.0967 |

#### Mốc 75%
| Cohort | Thuật toán (`week6_advanced`) | Test ROC-AUC | Test PR-AUC | Test F1 | Test Recall | Test Precision | Test Brier |
|---|---|---:|---:|---:|---:|---:|---:|
| `full` ($N=32,593$) | Logistic Regression | 0.9714 | 0.9793 | 0.9198 | 0.8938 | 0.9474 | 0.0608 |
| `full` ($N=32,593$) | Random Forest | 0.9735 | 0.9806 | 0.9205 | 0.8853 | 0.9586 | 0.0594 |
| `full` ($N=32,593$) | Gradient Boosting | 0.9738 | 0.9807 | 0.9227 | 0.8930 | 0.9543 | 0.0590 |
| `full` ($N=32,593$) | LightGBM | 0.9730 | 0.9803 | 0.9225 | 0.8914 | 0.9559 | 0.0590 |
| `pre_course_active` ($N=29,915$) | Logistic Regression | 0.9638 | 0.9698 | 0.8969 | 0.8550 | 0.9431 | 0.0688 |
| `pre_course_active` ($N=29,915$) | Random Forest | 0.9650 | 0.9712 | 0.9014 | 0.8540 | 0.9543 | 0.0675 |
| `pre_course_active` ($N=29,915$) | Gradient Boosting | 0.9668 | 0.9719 | 0.8983 | 0.8569 | 0.9438 | 0.0671 |
| `pre_course_active` ($N=29,915$) | LightGBM | 0.9670 | 0.9725 | 0.9033 | 0.8637 | 0.9467 | 0.0657 |

#### Mốc 100%
| Cohort | Thuật toán (`week6_advanced`) | Test ROC-AUC | Test PR-AUC | Test F1 | Test Recall | Test Precision | Test Brier |
|---|---|---:|---:|---:|---:|---:|---:|
| `full` ($N=32,593$) | Logistic Regression | 0.9819 | 0.9866 | 0.9373 | 0.9129 | 0.9631 | 0.0472 |
| `full` ($N=32,593$) | Random Forest | 0.9840 | 0.9882 | 0.9399 | 0.9032 | 0.9797 | 0.0449 |
| `full` ($N=32,593$) | Gradient Boosting | 0.9844 | 0.9884 | 0.9411 | 0.9166 | 0.9670 | 0.0438 |
| `full` ($N=32,593$) | LightGBM | 0.9840 | 0.9882 | 0.9431 | 0.9178 | 0.9699 | 0.0437 |
| `pre_course_active` ($N=29,915$) | Logistic Regression | 0.9774 | 0.9815 | 0.9269 | 0.8921 | 0.9646 | 0.0508 |
| `pre_course_active` ($N=29,915$) | Random Forest | 0.9794 | 0.9829 | 0.9250 | 0.8762 | 0.9795 | 0.0504 |
| `pre_course_active` ($N=29,915$) | Gradient Boosting | 0.9809 | 0.9839 | 0.9315 | 0.8969 | 0.9688 | 0.0482 |
| `pre_course_active` ($N=29,915$) | LightGBM | 0.9807 | 0.9838 | 0.9302 | 0.8993 | 0.9634 | 0.0483 |

---

## 5. Đột phá Early Warning: Cost-Sensitive + Validation-Tuned Threshold (36 Cấu hình qua 4 Lát cắt)

Trong ứng dụng Cảnh báo Sớm giáo dục, **bỏ sót sinh viên có nguy cơ (False Negative)** đắt giá hơn nhiều so với cảnh báo nhầm nhẹ (gửi email nhắc nhở). Pipeline tối ưu hóa ngưỡng $\tau^*$ **hoàn toàn trên tập Validation** theo nguyên tắc:
$$\tau^* = \arg\max_{\tau \in [0.15, 0.70]} F_1^{\text{val}}(\tau) \quad \text{sao cho} \quad \text{Recall}^{\text{val}}(\tau) \ge 0.76$$
sau đó đóng băng $\tau^*$ để chấm điểm một lần duy nhất trên tập Test (Zero Test Leakage):

### 5.1. Mốc 25%
| Cohort | Mô hình (`week6_advanced`) | Default $\tau=0.50$ Recall | Tuned $\tau^*$ (Val) | Val Recall ($\tau^*$) | **Test Recall** | Test Precision | **Test F1** | Test ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `dynamic_active` | Logistic Regression (Balanced) | 0.7216 | 0.44 | 0.7655 | **0.7751** | 0.6966 | **0.7338** | 0.8487 |
| `dynamic_active` | Random Forest (Balanced) | 0.6759 | 0.39 | 0.7880 | **0.7861** | 0.6725 | **0.7249** | 0.8449 |
| `dynamic_active` | LightGBM (Balanced) | 0.7152 | 0.44 | 0.7713 | **0.7564** | 0.6971 | **0.7256** | 0.8508 |
| `pre_course_active` | Logistic Regression (Balanced) | 0.7230 | 0.43 | 0.7952 | **0.7669** | 0.7924 | **0.7794** | 0.8742 |
| `pre_course_active` | Random Forest (Balanced) | 0.6999 | 0.38 | 0.8227 | **0.8011** | 0.7597 | **0.7798** | 0.8732 |
| `pre_course_active` | LightGBM (Balanced) | 0.7298 | 0.39 | 0.8154 | **0.7919** | 0.7780 | **0.7849** | 0.8765 |
| `full` | Logistic Regression (Balanced) | 0.7608 | 0.44 | 0.8158 | **0.7941** | 0.8425 | **0.8176** | 0.8968 |
| `full` | Random Forest (Balanced) | 0.7510 | 0.42 | 0.8178 | **0.8007** | 0.8364 | **0.8181** | 0.8958 |
| `full` | LightGBM (Balanced) | 0.7730 | 0.43 | 0.8166 | **0.8072** | 0.8482 | **0.8272** | 0.9009 |

### 5.2. Mốc 50%
| Cohort | Mô hình (`week6_advanced`) | Default $\tau=0.50$ Recall | Tuned $\tau^*$ (Val) | Val Recall ($\tau^*$) | **Test Recall** | Test Precision | **Test F1** | Test ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `dynamic_active` | Logistic Regression (Balanced) | 0.7821 | 0.55 | 0.7631 | 0.7494 | 0.7953 | **0.7717** | 0.9069 |
| `dynamic_active` | Random Forest (Balanced) | 0.7282 | 0.45 | 0.7684 | **0.7623** | 0.7705 | **0.7664** | 0.9026 |
| `dynamic_active` | LightGBM (Balanced) | 0.7563 | 0.49 | 0.7866 | **0.7646** | 0.7861 | **0.7752** | 0.9070 |
| `pre_course_active` | Logistic Regression (Balanced) | 0.8088 | 0.47 | 0.8255 | **0.8189** | 0.8915 | **0.8536** | 0.9361 |
| `pre_course_active` | Random Forest (Balanced) | 0.7982 | 0.44 | 0.8357 | **0.8179** | 0.8867 | **0.8509** | 0.9338 |
| `pre_course_active` | LightGBM (Balanced) | 0.8073 | 0.41 | 0.8530 | **0.8343** | 0.8787 | **0.8559** | 0.9344 |
| `full` | Logistic Regression (Balanced) | 0.8393 | 0.43 | 0.8703 | **0.8592** | 0.8911 | **0.8749** | 0.9457 |
| `full` ($N=32,593$) | Random Forest (Balanced) | 0.8360 | 0.50 | 0.8512 | **0.8360** | 0.9303 | **0.8807** | 0.9471 |
| `full` | LightGBM (Balanced) | 0.8417 | 0.48 | 0.8625 | **0.8454** | 0.9130 | **0.8779** | 0.9480 |

### 5.3. Mốc 75%
| Cohort | Mô hình (`week6_advanced`) | Default $\tau=0.50$ Recall | Tuned $\tau^*$ (Val) | Val Recall ($\tau^*$) | **Test Recall** | Test Precision | **Test F1** | Test ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `dynamic_active` | Logistic Regression (Balanced) | 0.8290 | 0.60 | 0.7849 | **0.7813** | 0.8577 | **0.8177** | 0.9426 |
| `dynamic_active` | Random Forest (Balanced) | 0.7615 | 0.47 | 0.7822 | **0.7795** | 0.8792 | **0.8263** | 0.9435 |
| `dynamic_active` | LightGBM (Balanced) | 0.8092 | 0.53 | 0.8002 | **0.7894** | 0.8506 | **0.8189** | 0.9430 |
| `pre_course_active` | Logistic Regression (Balanced) | 0.8574 | 0.50 | 0.8810 | **0.8574** | 0.9378 | **0.8958** | 0.9639 |
| `pre_course_active` | Random Forest (Balanced) | 0.8565 | 0.48 | 0.8786 | **0.8632** | 0.9497 | **0.9044** | 0.9657 |
| `pre_course_active` | LightGBM (Balanced) | 0.8646 | 0.45 | 0.8892 | **0.8762** | 0.9309 | **0.9027** | 0.9662 |
| `full` | Logistic Regression (Balanced) | 0.8897 | 0.54 | 0.8914 | **0.8808** | 0.9592 | **0.9183** | 0.9714 |
| `full` | Random Forest (Balanced) | 0.8861 | 0.47 | 0.9065 | **0.8926** | 0.9547 | **0.9226** | 0.9732 |
| `full` | LightGBM (Balanced) | 0.8906 | 0.49 | 0.9048 | **0.8922** | 0.9576 | **0.9238** | 0.9734 |

### 5.4. Mốc 100%
| Cohort | Mô hình (`week6_advanced`) | Default $\tau=0.50$ Recall | Tuned $\tau^*$ (Val) | Val Recall ($\tau^*$) | **Test Recall** | Test Precision | **Test F1** | Test ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `dynamic_active` | Logistic Regression (Balanced) | 0.8412 | 0.60 | 0.8400 | **0.8098** | 0.8978 | **0.8515** | 0.9593 |
| `dynamic_active` | Random Forest (Balanced) | 0.7863 | 0.48 | 0.8273 | **0.7922** | 0.9171 | **0.8501** | 0.9610 |
| `dynamic_active` | LightGBM (Balanced) | 0.8206 | 0.54 | 0.8489 | **0.8127** | 0.9090 | **0.8582** | 0.9616 |
| `pre_course_active` | Logistic Regression (Balanced) | 0.8950 | 0.49 | 0.9027 | **0.8964** | 0.9588 | **0.9266** | 0.9774 |
| `pre_course_active` | Random Forest (Balanced) | 0.8786 | 0.50 | 0.8969 | **0.8786** | 0.9791 | **0.9261** | 0.9797 |
| `pre_course_active` | LightGBM (Balanced) | 0.8974 | 0.53 | 0.9041 | **0.8940** | 0.9667 | **0.9289** | 0.9805 |
| `full` | Logistic Regression (Balanced) | 0.9097 | 0.63 | 0.9089 | **0.8946** | 0.9826 | **0.9365** | 0.9819 |
| `full` | Random Forest (Balanced) | 0.9036 | 0.48 | 0.9191 | **0.9064** | 0.9789 | **0.9413** | 0.9840 |
| `full` | LightGBM (Balanced) | 0.9113 | 0.45 | 0.9349 | **0.9166** | 0.9699 | **0.9425** | 0.9847 |

Tất cả các mô hình Early Warning ngay từ **mốc 25% trên `dynamic_active`** đều vượt đồng thời 3 tiêu chuẩn: **AUC $\ge 0.845$ (mục tiêu $\ge 0.80$)**, **Recall $\ge 0.756$ (mục tiêu $\ge 0.75$)** và **F1 $\ge 0.725$ (mục tiêu $\ge 0.70$)**.

---

## 6. Hệ thống Biểu đồ & Kiểm thử Tự động (Verification)

- **5 Biểu đồ phân tích Tuần 6 (300 DPI):**
  - [`26_temporal_trend_and_engagement_decay.png`](file:///c:/Users/mrore/Project_I/reports/figures/26_temporal_trend_and_engagement_decay.png)
  - [`27_inactivity_gap_and_consistency_analysis.png`](file:///c:/Users/mrore/Project_I/reports/figures/27_inactivity_gap_and_consistency_analysis.png)
  - [`28_regularity_weekend_and_burst_patterns.png`](file:///c:/Users/mrore/Project_I/reports/figures/28_regularity_weekend_and_burst_patterns.png)
  - [`29_week6_early_warning_breakthrough_25_50_75_100.png`](file:///c:/Users/mrore/Project_I/reports/figures/29_week6_early_warning_breakthrough_25_50_75_100.png)
  - [`30_week6_feature_importance_evolution.png`](file:///c:/Users/mrore/Project_I/reports/figures/30_week6_feature_importance_evolution.png)
- **Kiểm thử Unit Tests:** Bộ kiểm thử tích hợp trong [`notebooks/04_feature_engineering.ipynb`](file:///c:/Users/mrore/Project_I/notebooks/04_feature_engineering.ipynb) — **18/18 PASSED**, xác nhận 100% Zero Temporal Leakage, miền giá trị toán học, kích thước ma trận 114 biến, danh mục 92 đặc trưng và Test Recall $\ge 0.75$ tại mốc 25% `dynamic_active`.

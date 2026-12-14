# Nhật ký Kiểm tra, Chạy Tuần tự & Sửa lỗi Notebooks (`01`–`07`)

**Ngày thực hiện:** 14/12/2026  
**Phạm vi:** Chạy tuần tự toàn bộ 7 notebook trong `03_Code/Source_Code/notebooks/` (`01_data_loading.ipynb` $\rightarrow$ `07_model_explanation.ipynb`), khắc phục các lỗi tràn bộ nhớ (`MemoryError`, `CatBoostError: bad allocation`, `BrokenProcessPool`) và assertion test phụ thuộc cứng ID sinh viên.

---

## 1. Tổng quan Kết quả Chạy Tuần tự

| Notebook | Code cells đã chạy | Lỗi còn lại | Ghi chú sửa đổi |
| --- | :---: | :---: | --- |
| `01_data_loading.ipynb` | 8 / 8 | 0 | Không sửa code; chạy sạch. |
| `02_eda.ipynb` | 11 / 11 | 0 | Sửa lỗi tràn RAM `MemoryError` ở `build_snapshot_dataset` và dọn DataFrame trung gian. |
| `03_preprocessing.ipynb` | 10 / 10 | 0 | Không sửa code; chạy lại sạch (pass 9/9 unit tests) sau khi tab IDE ghi đè bản cũ. |
| `04_feature_engineering.ipynb` | 6 / 6 | 0 | Không sửa code; chạy sạch (pass 18/18 unit tests). |
| `05_baseline_models.ipynb` | 8 / 8 | 0 | Không sửa code; chạy sạch (pass 8/8 unit tests). |
| `06_advanced_models.ipynb` | 9 / 9 | 0 | Sửa lỗi `CatBoostError: bad allocation` bằng giới hạn luồng & giải phóng model theo từng fold. |
| `07_model_explanation.ipynb` | 7 / 7 | 0 | Sửa `BrokenProcessPool` ở `permutation_importance` và sửa `test_14` khỏi hardcode ID `#604918`. |

---

## 2. Chi tiết Các Chỉnh sửa Theo Từng File

### 2.1. `02_eda.ipynb` — Khắc phục `MemoryError: cannot allocate memory for array`
- **Nguyên nhân:** Hàm `build_snapshot_dataset` ở Cell 21 thực hiện `student_vle.merge(base[keys + ["cutoff_day"]], on=keys, how="inner")` trực tiếp trên 10.65 triệu dòng, đồng thời các Cell 3, 5, 11 giữ lại nhiều DataFrame trung gian cỡ 10 triệu dòng (`student_vle_dedup_exact`, `vle_with_type`, `daily_student`, `svle_week`, `weekly_student`), khiến `Int64Factorizer.hash_inner_join` của pandas bị tràn bộ nhớ Commit.
- **Thay đổi đã áp dụng:**
  - **Cell 1:** Thêm `import gc`.
  - **Cell 3, 5, 11:** Thêm `del ...; gc.collect()` để giải phóng các DataFrame trung gian lớn ngay sau khi tổng hợp xong.
  - **Cell 21 (`build_snapshot_dataset`):** Thay phép `merge` 10.65 triệu dòng bằng lọc trực tiếp qua mask boolean theo từng khóa học trong `courses` (22 dòng), giữ nguyên ngữ nghĩa và kết quả tính toán, đồng thời bổ sung `del ...; gc.collect()` trước khi `return df_snap`.

### 2.2. `06_advanced_models.ipynb` — Khắc phục `CatBoostError: bad allocation`
- **Nguyên nhân:** Ở Cell 9 (`Early Prediction` với `StackingClassifier`), `CatBoostClassifier` và các mô hình cây sử dụng `thread_count=-1` / `n_jobs=-1` (tạo toàn bộ số luồng CPU) và giữ đồng thời cả 2 dictionary `in_models` và `full_models` (mỗi dict chứa đầy đủ 4 mô hình kể cả `StackingClassifier`) trong bộ nhớ qua từng fold, gây vượt trần Commit Memory khi CatBoost cấp phát pool.
- **Thay đổi đã áp dụng:**
  - **Cell 1:** Thêm `import gc`.
  - **Cells 3, 5, 7, 9, 11, 13, 15:** Chuyển `thread_count=-1` $\rightarrow$ `thread_count=4` và `n_jobs=-1` $\rightarrow$ `n_jobs=4`.
  - **Cells 5, 7, 13:** Giải phóng biến mô hình/ma trận fold (`del ...; gc.collect()`) sau mỗi fold/biến thể hiệu chuẩn.
  - **Cell 9:** Khởi tạo, fit và giải phóng lần lượt từng mô hình `clf_in` và `clf_full` trong vòng lặp `for m_name in eval_models:` thay vì giữ đồng thời cả `in_models` và `full_models`.

### 2.3. `07_model_explanation.ipynb` — Khắc phục `BrokenProcessPool` & `test_14`
- **Nguyên nhân 1 (`BrokenProcessPool` ở Cell 5):** Lệnh `sklearn.inspection.permutation_importance(..., n_jobs=-1)` sinh hàng loạt tiến trình con `loky` và pickle `XGBClassifier` + `X_te`, dẫn đến lỗi `BrokenProcessPool` dưới ngưỡng bộ nhớ Commit hạn chế.
- **Nguyên nhân 2 (`AssertionError` ở `test_14` - Cell 13):** Sau khi chạy lại `06_advanced_models.ipynb` với cấu hình `n_jobs=4`, mô hình tái lập chọn sinh viên `385341` cho `longitudinal_trajectory` (thay vì `#604918` ở lần chạy cũ), khiến assertion cũ kiểm tra cứng `highest_education` trong `top5_shap_drivers` của `#604918` bị fail dù quy tắc hiển thị nhãn ordinal (`ERR-26`) vẫn hoạt động đúng (ví dụ `imd_band` của `385341` hiển thị `"0-10% (mã 0)"`).
- **Thay đổi đã áp dụng:**
  - **Cell 1:** Thêm `import gc`.
  - **Cell 3:** Chuyển `XGBClassifier(..., n_jobs=-1)` $\rightarrow$ `n_jobs=4`.
  - **Cell 5:** Chuyển `permutation_importance(..., n_jobs=-1)` $\rightarrow$ `n_jobs=1` (chạy trực tiếp trong tiến trình chính, không sinh subprocess `loky`).
  - **Cell 13 (`test_14_remediation_err13_err24_err25_err26_err28`):** Kiểm chứng trực tiếp `format_parent_raw_value` với `"A Level or Equivalent"` và kiểm tra toàn bộ các biến `ORDINAL_COLS` xuất hiện trong `longitudinal_trajectory` đều hiển thị nhãn phân loại hợp lệ (`(mã ...)` hoặc `Missing`), không bị rò số thô `0.0`.

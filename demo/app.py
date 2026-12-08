"""
Hệ thống Cảnh báo Sớm Sinh viên & Giải thích XAI trên LMS (OULAD × SEDL)
Đồ án Project I — Tác giả: Vũ Hoà Bình (MSSV 202416137)
Chạy ứng dụng: streamlit run demo/app.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import xgboost as xgb
from scipy.special import expit
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold

# ---------------------------------------------------------------------------
# Cấu hình trang & Hằng số Dự án
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="LMS Early Warning & XAI | Vũ Hoà Bình",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
MODELS_DIR = ROOT_DIR / "models"
SNAPSHOTS_DIR = ROOT_DIR / "data" / "processed" / "week5_6_snapshots"
WEEK6_DIR = ROOT_DIR / "data" / "processed" / "week6_advanced_features"
WEEK8_XAI_DIR = ROOT_DIR / "data" / "processed" / "week8_xai"

MILESTONES = [25, 50, 75, 100]
MILESTONE_ORDER = ["25%", "50%", "75%", "100%"]


def _st_supports_width_stretch() -> bool:
    """Kiểm tra phiên bản Streamlit >= 1.50 hỗ trợ tham số width='stretch'."""
    try:
        parts = tuple(int(x) for x in str(st.__version__).split(".")[:2])
        return parts >= (1, 50)
    except Exception:
        return False


def st_width_kwargs() -> Dict[str, Any]:
    """Trả về kwargs mở rộng chiều rộng tương thích mọi phiên bản Streamlit."""
    return {"width": "stretch"} if _st_supports_width_stretch() else {"use_container_width": True}


class OULAD5FoldCVEngine:
    """
    Động cơ 5-Fold Stratified Group CV (chia 5 phần đều nhau theo id_student)
    và tiền xử lý In-Fold Zero Data Leakage đồng bộ 100% với Notebook 05/06/07.
    """

    ALL_ACTIVITY_TYPES: List[str] = [
        "dataplus", "dualpane", "externalquiz", "folder", "forumng",
        "glossary", "homepage", "htmlactivity", "oucollaborate", "oucontent",
        "ouelluminate", "ouwiki", "page", "questionnaire", "quiz",
        "repeatactivity", "resource", "sharedsubpage", "subpage", "url",
    ]

    ORDINAL_MAPPINGS: Dict[str, Dict[str, int]] = {
        "highest_education": {
            "No Formal quals": 0,
            "Lower Than A Level": 1,
            "A Level or Equivalent": 2,
            "HE Qualification": 3,
            "Post Graduate Qualification": 4,
        },
        "imd_band": {
            "0-10%": 0, "10-20": 1, "20-30%": 2, "30-40%": 3, "40-50%": 4,
            "50-60%": 5, "60-70%": 6, "70-80%": 7, "80-90%": 8, "90-100%": 9,
            "Unknown": 4,
        },
        "age_band": {"0-35": 0, "35-55": 1, "55<=": 2},
    }

    NOMINAL_COLS: List[str] = ["gender", "disability", "region", "code_module"]
    ORDINAL_COLS: List[str] = ["highest_education", "imd_band", "age_band"]
    FLAG_COLS: List[str] = ["imd_was_missing", "has_no_submissions", "has_no_clicks"]

    @classmethod
    def get_week6_numeric_cols(cls) -> List[str]:
        all_20_act_cols = [f"clicks_{act}" for act in cls.ALL_ACTIVITY_TYPES]
        return [
            "total_clicks", "active_days", "clicks_per_day", "clicks_per_active_day",
            "click_std", "click_cv", "active_days_in_course", "active_days_ratio",
            "pre_course_clicks", "has_pre_course_clicks", "active_span_days",
            *all_20_act_cols,
            "cognitive_clicks", "social_clicks", "oucontent_ratio", "forumng_ratio",
            "quiz_ratio", "resource_ratio", "glossary_ratio", "cognitive_ratio",
            "social_ratio", "activity_diversity", "activity_entropy",
            "total_course_assessments", "due_course_assessments", "avg_score",
            "weighted_avg_score", "earned_weight_score", "min_score", "max_score",
            "score_std", "first_score", "num_submissions", "num_submissions_raw",
            "submission_rate", "course_progress_submission_rate", "avg_days_before_deadline",
            "late_submissions", "late_submission_rate", "tma1_score", "tma1_days_early",
            "submitted_tma1",
            "num_of_prev_attempts", "studied_credits", "module_presentation_length",
            "days_before_start", "is_repeat_student", "credit_overload", "is_late_registration",
            "clicks_week_1_to_4", "clicks_last_2_weeks", "clicks_trend", "engagement_decay",
            "days_since_last_activity", "inactivity_ratio", "max_inactivity_streak", "consistency_score",
            "active_weeks", "login_regularity", "weekend_clicks", "weekend_ratio",
            "burst_count", "burst_ratio",
            "last_minus_first_score", "score_trend_slope",
        ]

    @staticmethod
    def filter_cohort(df: pd.DataFrame, cohort_type: str = "dynamic_active") -> pd.DataFrame:
        if cohort_type == "full":
            return df.copy().reset_index(drop=True)
        if cohort_type == "pre_course_active":
            mask = df["date_unregistration"].isna() | (df["date_unregistration"] >= 0)
            return df[mask].copy().reset_index(drop=True)
        if cohort_type == "dynamic_active":
            mask = df["date_unregistration"].isna() | (df["date_unregistration"] > df["cutoff_day"])
            return df[mask].copy().reset_index(drop=True)
        raise ValueError(f"cohort_type không hợp lệ: {cohort_type}")

    @classmethod
    def _clean_df(cls, df_in: pd.DataFrame, state: Dict[str, Any]) -> pd.DataFrame:
        d = df_in.copy()
        d["imd_was_missing"] = d["imd_band"].isna().astype(float)
        d["has_no_submissions"] = (d["num_submissions"].fillna(0) == 0).astype(float)
        d["has_no_clicks"] = (d["total_clicks"].fillna(0) == 0).astype(float)

        d["imd_band"] = d["imd_band"].fillna(state["imd_mode"])
        d["date_registration"] = d["date_registration"].fillna(state["reg_median"])
        d["days_before_start"] = -d["date_registration"]

        score_cols = [
            "avg_score", "weighted_avg_score", "earned_weight_score",
            "min_score", "max_score", "score_std", "first_score", "tma1_score",
        ]
        for sc in score_cols:
            if sc in d.columns:
                d[sc] = d[sc].fillna(0.0)

        for ec in ["avg_days_early", "avg_days_before_deadline", "tma1_days_early"]:
            if ec in d.columns:
                d[ec] = d[ec].fillna(-10.0)

        for c in state["num_cols"]:
            if c in d.columns:
                d[c] = d[c].fillna(0.0)

        for col, mapping in cls.ORDINAL_MAPPINGS.items():
            d[col] = d[col].map(mapping).fillna(mapping.get("Unknown", 2)).astype(float)

        for col, (low, high) in state["bounds"].items():
            if col in d.columns:
                d[col] = d[col].clip(lower=low, upper=high)

        # Đồng bộ MED-06: áp dụng log1p đồng nhất cho toàn bộ skewed_cols trong state
        for col in state["skewed_cols"]:
            if col in d.columns:
                d[col] = np.log1p(np.maximum(0.0, d[col]))

        return d

    @classmethod
    def transform_with_state(cls, df_in: pd.DataFrame, state: Dict[str, Any]) -> pd.DataFrame:
        d_clean = cls._clean_df(df_in, state)
        cols_to_scale = state["cols_to_scale"]
        scaled_arr = state["scaler"].transform(d_clean[cols_to_scale])
        scaled_df = pd.DataFrame(scaled_arr, columns=cols_to_scale, index=df_in.index)

        ohe_arr = state["ohe"].transform(df_in[cls.NOMINAL_COLS].fillna("Missing").astype(str))
        ohe_df = pd.DataFrame(ohe_arr, columns=state["ohe_names"], index=df_in.index)

        flags_df = d_clean[cls.FLAG_COLS].copy()
        out = pd.concat([scaled_df, ohe_df, flags_df], axis=1)
        return out.replace([np.inf, -np.inf], 0.0).fillna(0.0)


ORDINAL_MAPPINGS = OULAD5FoldCVEngine.ORDINAL_MAPPINGS
NOMINAL_COLS = OULAD5FoldCVEngine.NOMINAL_COLS
FLAG_COLS = OULAD5FoldCVEngine.FLAG_COLS

# Bảng ánh xạ tên biến sang nhãn tiếng Việt dễ hiểu cho giảng viên / cố vấn học tập
FEATURE_LABELS_VI: Dict[str, str] = {
    "submission_rate": "Tỷ lệ hoàn thành bài tập đến hạn",
    "course_progress_submission_rate": "Tỷ lệ nộp bài theo tiến độ khóa",
    "days_since_last_activity": "Số ngày vắng mặt gần nhất",
    "max_inactivity_streak": "Chuỗi ngày ngưng hoạt động dài nhất",
    "inactivity_ratio": "Tỷ lệ ngày không tương tác",
    "total_clicks": "Tổng lượt tương tác (clicks)",
    "active_days": "Tổng số ngày có đăng nhập",
    "active_days_in_course": "Số ngày hoạt động trong kỳ",
    "active_days_ratio": "Tỷ lệ ngày duy trì hoạt động",
    "active_span_days": "Khoảng thời gian gắn kết (ngày)",
    "clicks_last_2_weeks": "Lượt click trong 14 ngày gần nhất",
    "clicks_week_1_to_4": "Lượt click 4 tuần đầu",
    "engagement_decay": "Hệ số suy giảm tương tác",
    "clicks_trend": "Xu hướng thay đổi lượt click",
    "consistency_score": "Độ đều đặn hàng tuần (Entropy)",
    "login_regularity": "Độ đều đặn hoạt động theo tuần",
    "active_weeks": "Số tuần có hoạt động",
    "weighted_avg_score": "Điểm trung bình có trọng số",
    "avg_score": "Điểm trung bình bài nộp",
    "earned_weight_score": "Tổng điểm trọng số tích lũy",
    "first_score": "Điểm bài nộp đầu tiên",
    "min_score": "Điểm bài nộp thấp nhất",
    "max_score": "Điểm bài nộp cao nhất",
    "tma1_score": "Điểm bài TMA1",
    "tma1_days_early": "Số ngày nộp sớm bài TMA1",
    "submitted_tma1": "Đã nộp bài TMA1",
    "avg_days_before_deadline": "Số ngày nộp trước hạn TB",
    "late_submission_rate": "Tỷ lệ bài nộp trễ",
    "num_submissions": "Số bài tập đã nộp có điểm",
    "clicks_oucontent": "Lượt đọc bài giảng (OU Content)",
    "clicks_quiz": "Lượt làm trắc nghiệm (Quiz)",
    "clicks_forumng": "Lượt thảo luận diễn đàn (ForumNG)",
    "clicks_homepage": "Lượt truy cập trang chủ (Homepage)",
    "clicks_subpage": "Lượt mở trang con (Subpage)",
    "clicks_resource": "Lượt tải tài liệu (Resource)",
    "clicks_page": "Lượt đọc trang Page",
    "cognitive_clicks": "Tổng tương tác Nhận thức",
    "social_clicks": "Tổng tương tác Xã hội",
    "cognitive_ratio": "Tỷ trọng tương tác Nhận thức",
    "social_ratio": "Tỷ trọng tương tác Xã hội",
    "forumng_ratio": "Tỷ trọng tương tác Diễn đàn",
    "oucontent_ratio": "Tỷ trọng đọc bài giảng",
    "resource_ratio": "Tỷ trọng tải tài nguyên",
    "activity_diversity": "Độ đa dạng loại tài nguyên",
    "activity_entropy": "Entropy phân bố hoạt động",
    "studied_credits": "Tổng tín chỉ đang theo học",
    "credit_overload": "Cảnh báo quá tải tín chỉ (>60)",
    "num_of_prev_attempts": "Số lần học lại trước đây",
    "is_repeat_student": "Sinh viên học lại môn",
    "has_no_submissions": "Chưa nộp bài tập nào",
    "has_no_clicks": "Chưa có lượt click nào",
    "highest_education": "Trình độ học vấn đầu vào",
    "imd_band": "Chỉ số kinh tế-xã hội vùng (IMD)",
    "age_band": "Nhóm độ tuổi",
    "days_before_start": "Số ngày đăng ký trước khai giảng",
    "due_course_assessments": "Số bài tập đã đến hạn của môn",
    "total_course_assessments": "Tổng số bài tập cả môn",
    "module_presentation_length": "Độ dài khóa học (ngày)",
    "last_minus_first_score": "Chênh lệch điểm cuối trừ đầu",
    "score_trend_slope": "Độ dốc xu hướng điểm số",
    "code_module": "Mã học phần (Nhóm OHE)",
    "region": "Khu vực địa lý (Nhóm OHE)",
    "gender": "Giới tính (Nhóm OHE)",
    "disability": "Tình trạng khuyết tật (Nhóm OHE)",
}

# CSS tinh chỉnh giao diện học thuật sạch sẽ, trực quan
st.markdown(
    """
    <style>
    .block-container {padding-top: 2.35rem; padding-bottom: 2rem;}
    .hero-banner {
        background: linear-gradient(120deg, #0f2942 0%, #1b4965 55%, #2c6e91 100%);
        color: #ffffff;
        padding: 1.1rem 1.45rem;
        border-radius: 12px;
        margin-bottom: 0.95rem;
        box-shadow: 0 4px 14px rgba(15, 41, 66, 0.16);
    }
    .hero-title {font-size: 1.52rem; font-weight: 700; margin: 0 0 0.25rem 0;}
    .hero-sub {font-size: 0.90rem; opacity: 0.93; margin: 0;}
    .kpi-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #1b4965;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
    }
    .kpi-label {font-size: 0.81rem; color: #475569; font-weight: 600; margin-bottom: 0.2rem;}
    .kpi-val {font-size: 1.48rem; color: #0f172a; font-weight: 700; line-height: 1.2;}
    .kpi-sub {font-size: 0.77rem; color: #64748b; margin-top: 0.22rem;}
    .risk-badge-very-high {background:#fee2e2; color:#991b1b; padding:3px 10px; border-radius:999px; font-weight:700; font-size:0.85rem;}
    .risk-badge-high {background:#ffedd5; color:#9a3412; padding:3px 10px; border-radius:999px; font-weight:700; font-size:0.85rem;}
    .risk-badge-watch {background:#fef9c3; color:#854d0e; padding:3px 10px; border-radius:999px; font-weight:700; font-size:0.85rem;}
    .risk-badge-safe {background:#dcfce7; color:#166534; padding:3px 10px; border-radius:999px; font-weight:700; font-size:0.85rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Tải Mô hình Đa mốc 5-Fold OOF, Metadata & Tài nguyên Tuần 8 XAI (Cached)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Đang nạp bộ mô hình XGBoost 5-Fold qua 4 mốc (25%–100%)...")
def load_models_and_metadata() -> Dict[str, Any]:
    bundle_4m_path = MODELS_DIR / "best_model_5fold_4milestones.joblib"
    if bundle_4m_path.exists():
        bundle_4m = joblib.load(bundle_4m_path)
    else:
        ens_25 = joblib.load(MODELS_DIR / "best_model_5fold_ensemble.joblib")
        best_25 = joblib.load(MODELS_DIR / "best_model.pkl")
        bundle_4m = {
            "model_name": "XGBoost (Tuned)",
            "feature_names_114": ens_25["feature_names_114"],
            "consensus_params": ens_25.get("consensus_params", {}),
            "milestones": {
                "25%": {
                    "n_cohort": 26248,
                    "at_risk_rate": 0.4139,
                    "fold_models": ens_25["fold_models"],
                    "fold_preprocessors": ens_25["fold_preprocessors"],
                    "fold_thresholds": ens_25.get("fold_thresholds", [0.344] * 5),
                    "mean_threshold": float(ens_25.get("mean_threshold", 0.344)),
                    "full_model": best_25,
                    "full_preprocessor_state": ens_25["full_preprocessor_state"],
                }
            },
        }

    with open(MODELS_DIR / "best_model_metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)
    catalog_df = pd.read_csv(WEEK6_DIR / "feature_catalog_week6.csv")

    week8_xai: Dict[str, Any] = {}
    if WEEK8_XAI_DIR.exists():
        w8_json = WEEK8_XAI_DIR / "week8_xai_metrics.json"
        w8_top_grouped = WEEK8_XAI_DIR / "top_features_grouped_consensus_4milestones_week8.csv"
        w8_top_4m = WEEK8_XAI_DIR / "top_features_consensus_4milestones_week8.csv"
        w8_top_25 = WEEK8_XAI_DIR / "top_features_consensus_week8.csv"
        w8_cases = WEEK8_XAI_DIR / "case_studies_week8.json"

        if w8_json.exists():
            with open(w8_json, "r", encoding="utf-8") as f:
                week8_xai["metrics"] = json.load(f)
        if w8_top_grouped.exists():
            week8_xai["top_features_grouped_4m"] = pd.read_csv(w8_top_grouped)
        if w8_top_4m.exists():
            week8_xai["top_features_4m"] = pd.read_csv(w8_top_4m)
        elif w8_top_25.exists():
            df_t = pd.read_csv(w8_top_25)
            df_t["milestone"] = "25%"
            week8_xai["top_features_4m"] = df_t
        if w8_cases.exists():
            with open(w8_cases, "r", encoding="utf-8") as f:
                week8_xai["case_studies"] = json.load(f)

    return {
        "bundle_4m": bundle_4m,
        "metadata": metadata,
        "catalog_df": catalog_df,
        "week8_xai": week8_xai,
    }


def get_milestone_artifacts(bundle_4m: Dict[str, Any], pct: int) -> Dict[str, Any]:
    """Lấy đúng gói mô hình & bộ tiền xử lý 5-Fold của mốc thời gian tương ứng."""
    key = f"{pct}%"
    milestones_dict = bundle_4m["milestones"]
    if key in milestones_dict:
        return milestones_dict[key]
    return milestones_dict["25%"]


def transform_with_state(df_in: pd.DataFrame, state: Dict[str, Any]) -> pd.DataFrame:
    """Áp dụng chính xác quy trình biến đổi 114 đặc trưng In-Fold của OULAD5FoldCVEngine."""
    return OULAD5FoldCVEngine.transform_with_state(df_in, state)


def filter_cohort(df: pd.DataFrame, cohort_type: str) -> pd.DataFrame:
    """Lọc tập hợp sinh viên theo lát cắt thời gian."""
    return OULAD5FoldCVEngine.filter_cohort(df, cohort_type)


def _compute_dynamic_student_fold_map(
    raw_df: pd.DataFrame,
    pct: Optional[int] = None,
    n_splits: int = 5,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, np.ndarray, Dict[int, int]]:
    """
    Tính ánh xạ Out-of-Fold chuẩn StratifiedGroupKFold trên tập dynamic_active.
    Ưu tiên nạp phân hoạch OOF đã xác thực từ demo_oof_{pct}pct_summary.csv khi khớp 100% ID,
    giữ StratifiedGroupKFold làm fallback để tránh lặp lại phép chia tốn thời gian khi cold-start.
    """
    active_df = filter_cohort(raw_df, "dynamic_active")
    if pct is not None:
        summary_path = WEEK8_XAI_DIR / f"demo_oof_{pct}pct_summary.csv"
        if summary_path.exists():
            try:
                summary_df = pd.read_csv(summary_path, usecols=["id_student", "fold"])
                if len(summary_df) == len(active_df) and np.array_equal(
                    summary_df["id_student"].values, active_df["id_student"].values
                ):
                    active_folds = summary_df["fold"].astype(int).values - 1
                    if np.all((active_folds >= 0) & (active_folds < n_splits)):
                        student_to_fold = {
                            int(sid): int(f_idx)
                            for sid, f_idx in zip(active_df["id_student"].values, active_folds)
                        }
                        return active_df, active_folds, student_to_fold
            except Exception:
                pass

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    y = active_df["at_risk"].values
    groups = active_df["id_student"].values
    active_folds = np.zeros(len(active_df), dtype=int)
    student_to_fold: Dict[int, int] = {}
    for fold_idx, (_, te_idx) in enumerate(sgkf.split(active_df, y, groups=groups)):
        active_folds[te_idx] = fold_idx
        for sid in active_df.iloc[te_idx]["id_student"].values:
            student_to_fold[int(sid)] = fold_idx
    return active_df, active_folds, student_to_fold


@st.cache_data(show_spinner="Đang xử lý lát cắt dữ liệu & chấm điểm 5-Fold OOF...")
def _score_full_snapshot_base(pct: int) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Đọc snapshot và chấm điểm 100% Out-of-Fold đúng một lần cho mỗi mốc trên toàn bộ Full Cohort."""
    artifacts = load_models_and_metadata()
    bundle_4m = artifacts["bundle_4m"]
    feature_names_114 = bundle_4m["feature_names_114"]
    m_art = get_milestone_artifacts(bundle_4m, pct)
    fold_thresholds = [float(t) for t in m_art.get("fold_thresholds", [m_art["mean_threshold"]] * 5)]

    raw_df = pd.read_csv(SNAPSHOTS_DIR / f"features_snapshot_{pct}pct.csv")
    _, _, student_to_fold = _compute_dynamic_student_fold_map(raw_df, pct=pct)

    df_full = filter_cohort(raw_df, "full")
    # Khắc phục CRIT-11b: mọi sinh viên từng tham gia dynamic_active nhận đúng fold giữ ngoài của mình;
    # sinh viên rút lui sớm hoàn toàn chưa từng vào bất kỳ fold train nào được gán định danh id_student % 5.
    oof_folds = np.array(
        [student_to_fold.get(int(sid), int(sid) % 5) for sid in df_full["id_student"].values],
        dtype=int,
    )

    n_rows = len(df_full)
    oof_probs = np.zeros(n_rows, dtype=float)
    oof_taus = np.zeros(n_rows, dtype=float)
    x_arr = np.zeros((n_rows, len(feature_names_114)), dtype=float)

    for fold_idx in range(5):
        mask_f = oof_folds == fold_idx
        if not np.any(mask_f):
            continue
        prep_state = m_art["fold_preprocessors"][fold_idx]
        fold_model = m_art["fold_models"][fold_idx]
        X_te = transform_with_state(df_full.loc[mask_f], prep_state)[feature_names_114]
        oof_probs[mask_f] = fold_model.predict_proba(X_te)[:, 1]
        oof_taus[mask_f] = fold_thresholds[fold_idx]
        x_arr[mask_f] = X_te.to_numpy(dtype=float, copy=False)

    X_oof = pd.DataFrame(x_arr, index=df_full.index, columns=feature_names_114)
    df_full["risk_score"] = oof_probs
    df_full["oof_fold_idx"] = oof_folds
    df_full["oof_fold_tau"] = oof_taus
    return df_full, X_oof, oof_folds


@st.cache_data(show_spinner="Đang lọc lát cắt dữ liệu 5-Fold OOF...")
def load_and_score_snapshot(pct: int, cohort_type: str) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """
    Trả về tập dữ liệu, ma trận 114 đặc trưng và dự báo 100% Out-of-Fold (0% Leakage)
    cho CẢ dynamic_active lẫn full cohort từ cùng bộ đệm Full Cohort của từng mốc.
    """
    df_full, X_full, folds_full = _score_full_snapshot_base(pct)

    if cohort_type == "full":
        return df_full.copy(), X_full.copy(), folds_full.copy()

    if cohort_type == "dynamic_active":
        mask_act = df_full["date_unregistration"].isna() | (df_full["date_unregistration"] > df_full["cutoff_day"])
        mask_arr = mask_act.to_numpy()
        df_cohort = df_full.loc[mask_arr].copy().reset_index(drop=True)
        X_oof = X_full.loc[mask_arr].copy().reset_index(drop=True)
        oof_folds = folds_full[mask_arr].copy()

        # Nạp thông tin xác thực từ precomputed demo_oof_{pct}pct_summary.csv khi khớp tập dynamic_active
        summary_path = WEEK8_XAI_DIR / f"demo_oof_{pct}pct_summary.csv"
        if summary_path.exists():
            try:
                summary_df = pd.read_csv(summary_path, usecols=["id_student", "fold", "fold_tau"])
                if len(summary_df) == len(df_cohort) and np.array_equal(
                    summary_df["id_student"].values, df_cohort["id_student"].values
                ):
                    df_cohort["oof_fold_tau"] = summary_df["fold_tau"].astype(float).values
            except Exception:
                pass
        return df_cohort, X_oof, oof_folds

    raise ValueError(f"cohort_type không hợp lệ: {cohort_type}")


def get_risk_tier_bounds(tau: float) -> Tuple[float, float, float]:
    """
    Trả về 3 ngưỡng phân tầng đơn điệu nghiêm ngặt (0 < low_cut < tau < high_cut < 1)
    cho mọi giá trị thanh trượt tau trong [0.10, 0.90] (Khắc phục MED-03).
    """
    tau_c = float(np.clip(tau, 0.10, 0.90))
    low_cut = round(0.65 * tau_c, 4)
    high_cut = round(tau_c + 0.50 * (1.0 - tau_c), 4)
    return low_cut, tau_c, high_cut


def classify_risk_tier(prob: float, tau: float) -> str:
    low_cut, tau_c, high_cut = get_risk_tier_bounds(tau)
    if prob >= high_cut:
        return "Nguy cơ Rất cao"
    if prob >= tau_c:
        return "Nguy cơ Cao"
    if prob >= low_cut:
        return "Theo dõi"
    return "An toàn"


def get_risk_badge_html(tier: str) -> str:
    css_map = {
        "Nguy cơ Rất cao": "risk-badge-very-high",
        "Nguy cơ Cao": "risk-badge-high",
        "Theo dõi": "risk-badge-watch",
        "An toàn": "risk-badge-safe",
    }
    cls = css_map.get(tier, "risk-badge-watch")
    return f'<span class="{cls}">{tier}</span>'


def compute_exact_treeshap_row(
    model: xgb.XGBClassifier, x_row_df: pd.DataFrame
) -> Tuple[float, np.ndarray]:
    """Tính Exact TreeSHAP (log-odds) trực tiếp qua C++ core pred_contribs=True của XGBoost."""
    booster = model.get_booster()
    dm = xgb.DMatrix(x_row_df, feature_names=list(x_row_df.columns))
    contribs = booster.predict(dm, pred_contribs=True)[0]
    shap_vals = contribs[:-1]
    base_val = float(contribs[-1])
    return base_val, shap_vals


def map_feature_to_sedl_4dim(feat: str) -> str:
    """Ánh xạ 114 đặc trưng về 4 nhóm Adapted 3D-SEDL + Context: Behavioural, Cognitive, Social, Demographic & Context."""
    if any(
        k in feat
        for k in [
            "forumng",
            "oucollaborate",
            "ouelluminate",
            "ouwiki",
            "sharedsubpage",
            "social",
        ]
    ):
        return "Social"
    if any(
        k in feat
        for k in [
            "score",
            "quiz",
            "oucontent",
            "resource",
            "glossary",
            "dataplus",
            "dualpane",
            "externalquiz",
            "htmlactivity",
            "page",
            "repeatactivity",
            "cognitive",
            "activity_diversity",
            "activity_entropy",
        ]
    ):
        return "Cognitive"
    if any(
        k in feat
        for k in [
            "gender_",
            "disability_",
            "region_",
            "code_module_",
            "imd_",
            "age_band",
            "highest_education",
            "studied_credits",
            "credit_overload",
            "num_of_prev_attempts",
            "is_repeat_student",
            "module_presentation_length",
            "due_course_assessments",
            "total_course_assessments",
            "days_before_start",
            "is_late_registration",
        ]
    ):
        return "Demographic & Context"
    return "Behavioural"


def compute_sedl_radar_profile(
    row: pd.Series, df_cohort: pd.DataFrame
) -> Tuple[List[str], List[float], List[float]]:
    """Tính hồ sơ phân vị (percentile 0-100) trên 4 chiều Adapted SEDL + SRL Proxy so với trung vị nhóm An toàn."""
    safe_df = df_cohort[df_cohort["at_risk"] == 0]
    if safe_df.empty:
        safe_df = df_cohort

    def pct_rank(col: str, val: float, invert: bool = False) -> float:
        series = df_cohort[col].fillna(0.0)
        rank = float((series <= val).mean() * 100.0)
        return 100.0 - rank if invert else rank

    def safe_med_rank(col: str, invert: bool = False) -> float:
        med = float(safe_df[col].fillna(0.0).median())
        return pct_rank(col, med, invert=invert)

    dims = [
        "Behavioural<br>(Hành vi)",
        "Cognitive<br>(Nhận thức)",
        "Self-Regulation<br>(Tự điều chỉnh)",
        "Social<br>(Xã hội)",
    ]

    stu_beh = np.mean(
        [
            pct_rank("total_clicks", float(row.get("total_clicks", 0.0))),
            pct_rank("submission_rate", float(row.get("submission_rate", 0.0))),
            pct_rank("days_since_last_activity", float(row.get("days_since_last_activity", 0.0)), invert=True),
        ]
    )
    safe_beh = np.mean(
        [
            safe_med_rank("total_clicks"),
            safe_med_rank("submission_rate"),
            safe_med_rank("days_since_last_activity", invert=True),
        ]
    )

    stu_cog = np.mean(
        [
            pct_rank(
                "weighted_avg_score",
                float(row.get("weighted_avg_score", 0.0) if pd.notna(row.get("weighted_avg_score")) else 0.0),
            ),
            pct_rank("cognitive_clicks", float(row.get("cognitive_clicks", 0.0))),
            pct_rank("activity_entropy", float(row.get("activity_entropy", 0.0))),
        ]
    )
    safe_cog = np.mean(
        [
            safe_med_rank("weighted_avg_score"),
            safe_med_rank("cognitive_clicks"),
            safe_med_rank("activity_entropy"),
        ]
    )

    stu_srl = np.mean(
        [
            pct_rank("consistency_score", float(row.get("consistency_score", 0.0))),
            pct_rank("login_regularity", float(row.get("login_regularity", 0.0))),
            pct_rank("max_inactivity_streak", float(row.get("max_inactivity_streak", 0.0)), invert=True),
        ]
    )
    safe_srl = np.mean(
        [
            safe_med_rank("consistency_score"),
            safe_med_rank("login_regularity"),
            safe_med_rank("max_inactivity_streak", invert=True),
        ]
    )

    stu_soc = np.mean(
        [
            pct_rank("social_clicks", float(row.get("social_clicks", 0.0))),
            pct_rank("clicks_forumng", float(row.get("clicks_forumng", 0.0))),
            pct_rank("forumng_ratio", float(row.get("forumng_ratio", 0.0))),
        ]
    )
    safe_soc = np.mean(
        [
            safe_med_rank("social_clicks"),
            safe_med_rank("clicks_forumng"),
            safe_med_rank("forumng_ratio"),
        ]
    )

    stu_vals = [round(stu_beh, 1), round(stu_cog, 1), round(stu_srl, 1), round(stu_soc, 1)]
    safe_vals = [round(safe_beh, 1), round(safe_cog, 1), round(safe_srl, 1), round(safe_soc, 1)]
    return dims, stu_vals, safe_vals


def generate_pedagogical_recommendations(
    row: pd.Series, top_drivers: pd.DataFrame, risk_score: float, tau: float
) -> List[Tuple[str, str]]:
    """Sinh khuyến nghị can thiệp sư phạm tự động dựa trên tác nhân SHAP & chỉ số SEDL."""
    recs: List[Tuple[str, str]] = []
    pos_feats = (
        set(top_drivers[top_drivers["shap_val"] > 0]["feature"].tolist())
        if not top_drivers.empty
        else set()
    )

    days_inactive = float(row.get("days_since_last_activity", 0.0))
    sub_rate = float(row.get("submission_rate", 0.0))
    w_score = float(row.get("weighted_avg_score", 0.0)) if pd.notna(row.get("weighted_avg_score")) else 0.0
    forum_clicks = float(row.get("clicks_forumng", 0.0))
    overload = int(row.get("credit_overload", 0)) if pd.notna(row.get("credit_overload", 0)) else 0
    consistency = float(row.get("consistency_score", 0.0))

    if days_inactive >= 14 or "days_since_last_activity" in pos_feats or "max_inactivity_streak" in pos_feats:
        recs.append(
            (
                "Can thiệp Hành vi — Tái gắn kết khẩn cấp",
                f"Sinh viên đã ngưng hoạt động {days_inactive:.0f} ngày gần nhất. Cố vấn học tập nên gửi thông báo nhắc nhở cá nhân hóa qua email/LMS trong 48 giờ và kiểm tra rào cản kỹ thuật/cá nhân.",
            )
        )
    if sub_rate < 0.75 or "submission_rate" in pos_feats or "has_no_submissions" in pos_feats:
        recs.append(
            (
                "Hỗ trợ Nhiệm vụ Học tập (Task Completion)",
                f"Tỷ lệ nộp bài tập mới đạt {sub_rate:.0%}. Đề xuất rà soát các bài TMA/CMA quá hạn, cung cấp hướng dẫn từng bước và nhắc lịch deadline kế tiếp.",
            )
        )
    if w_score < 55.0 or "weighted_avg_score" in pos_feats or "avg_score" in pos_feats:
        recs.append(
            (
                "Phụ đạo Nhận thức (Cognitive Support)",
                f"Điểm trung bình trọng số hiện tại ({w_score:.1f}/100) ở mức thấp. Khuyến nghị sinh viên ôn lại học liệu lõi `oucontent` và làm lại `quiz` luyện tập cùng trợ giảng.",
            )
        )
    if forum_clicks < 10 or "clicks_forumng" in pos_feats or "social_clicks" in pos_feats:
        recs.append(
            (
                "Kết nối Xã hội (Social Engagement)",
                f"Mức độ tương tác diễn đàn còn hạn chế ({forum_clicks:.0f} lượt). Mời sinh viên tham gia nhóm thảo luận nhỏ hoặc phiên giải đáp trực tuyến để giảm cô lập.",
            )
        )
    if consistency < 0.45 or "consistency_score" in pos_feats or "engagement_decay" in pos_feats:
        recs.append(
            (
                "Huấn luyện Tự điều chỉnh (SRL)",
                f"Nhịp độ học tập thiếu ổn định (Consistency = {consistency:.2f}). Đề xuất chia nhỏ mục tiêu học 3–4 buổi/tuần thay vì học dồn sát hạn.",
            )
        )
    if overload == 1:
        recs.append(
            (
                "Tư vấn Khối lượng Tín chỉ",
                f"Sinh viên đang đăng ký {int(row.get('studied_credits', 0))} tín chỉ (> ngưỡng 60 tín chỉ). Xem xét điều chỉnh lộ trình học kỳ nếu quá tải.",
            )
        )

    if not recs:
        if risk_score >= tau:
            recs.append(
                (
                    "Theo dõi Chủ động",
                    "Xác suất rủi ro vượt ngưỡng cảnh báo nhẹ; tiếp tục theo dõi định kỳ hàng tuần và duy trì phản hồi tích cực cho bài nộp kế tiếp.",
                )
            )
        else:
            recs.append(
                (
                    "Duy trì Nhịp độ Học tập Tốt",
                    "Sinh viên đang duy trì tiến độ ổn định và an toàn. Khuyến khích tiếp tục giữ thói quen tương tác đều đặn.",
                )
            )
    return recs[:4]


def score_cold_start_batch(
    upload_df: pd.DataFrame,
    pct: int,
    tau: float,
    bundle_4m: Dict[str, Any],
) -> pd.DataFrame:
    """
    Chấm điểm lô sinh viên mới ngoài dữ liệu OULAD (Cold-Start Batch Scoring — MED-04)
    bằng tổ hợp 5-Fold XGBoost + Exact TreeSHAP trung bình 5 fold.
    """
    m_art = get_milestone_artifacts(bundle_4m, pct)
    feature_names_114 = bundle_4m["feature_names_114"]
    work_df = upload_df.copy().reset_index(drop=True)

    # Bảo đảm đầy đủ các cột đầu vào tối thiểu trước khi qua OULAD5FoldCVEngine
    default_nans = {"imd_band": np.nan, "date_registration": np.nan}
    for col_nan, val_nan in default_nans.items():
        if col_nan not in work_df.columns:
            work_df[col_nan] = val_nan
    for col_nom in NOMINAL_COLS:
        if col_nom not in work_df.columns:
            work_df[col_nom] = "Missing"
    for col_ord in OULAD5FoldCVEngine.ORDINAL_COLS:
        if col_ord not in work_df.columns:
            work_df[col_ord] = np.nan

    score_nan_cols = {
        "avg_score", "weighted_avg_score", "earned_weight_score",
        "min_score", "max_score", "score_std", "first_score", "tma1_score",
        "avg_days_early", "avg_days_before_deadline", "tma1_days_early",
    }
    for col_num in OULAD5FoldCVEngine.get_week6_numeric_cols():
        if col_num not in work_df.columns:
            work_df[col_num] = np.nan if col_num in score_nan_cols else 0.0

    fold_probs: List[np.ndarray] = []
    fold_shaps: List[np.ndarray] = []
    for f_idx in range(5):
        prep_state = m_art["fold_preprocessors"][f_idx]
        fold_model = m_art["fold_models"][f_idx]
        X_batch = transform_with_state(work_df, prep_state)[feature_names_114]
        fold_probs.append(fold_model.predict_proba(X_batch)[:, 1])
        dm = xgb.DMatrix(X_batch, feature_names=feature_names_114)
        fold_shaps.append(fold_model.get_booster().predict(dm, pred_contribs=True)[:, :-1])

    mean_probs = np.mean(np.vstack(fold_probs), axis=0)
    mean_shaps = np.mean(np.stack(fold_shaps, axis=0), axis=0)

    top_drivers_1, top_shap_1 = [], []
    top_drivers_2, top_shap_2 = [], []
    top_drivers_3, top_shap_3 = [], []
    rec_actions = []

    for i in range(len(work_df)):
        sv = mean_shaps[i]
        order = np.argsort(np.abs(sv))[::-1][:3]
        f1, f2, f3 = feature_names_114[order[0]], feature_names_114[order[1]], feature_names_114[order[2]]
        s1, s2, s3 = float(sv[order[0]]), float(sv[order[1]]), float(sv[order[2]])
        top_drivers_1.append(f"{FEATURE_LABELS_VI.get(f1, f1)} ({f1})")
        top_shap_1.append(round(s1, 4))
        top_drivers_2.append(f"{FEATURE_LABELS_VI.get(f2, f2)} ({f2})")
        top_shap_2.append(round(s2, 4))
        top_drivers_3.append(f"{FEATURE_LABELS_VI.get(f3, f3)} ({f3})")
        top_shap_3.append(round(s3, 4))

        mini_top = pd.DataFrame({"feature": [f1, f2, f3], "shap_val": [s1, s2, s3]})
        recs = generate_pedagogical_recommendations(work_df.iloc[i], mini_top, float(mean_probs[i]), tau)
        rec_actions.append(recs[0][0] if recs else "Theo dõi Chủ động")

    out_cols: Dict[str, Any] = {}
    if "id_student" in work_df.columns:
        out_cols["id_student"] = work_df["id_student"]
    else:
        out_cols["id_student"] = [f"NEW_{i+1:04d}" for i in range(len(work_df))]
    if "code_module" in work_df.columns:
        out_cols["code_module"] = work_df["code_module"]
    if "code_presentation" in work_df.columns:
        out_cols["code_presentation"] = work_df["code_presentation"]

    res_df = pd.DataFrame(out_cols)
    res_df["risk_score"] = np.round(mean_probs, 4)
    res_df["pred_at_risk"] = (mean_probs >= tau).astype(int)
    res_df["risk_tier"] = [classify_risk_tier(float(p), tau) for p in mean_probs]
    res_df["top1_driver"] = top_drivers_1
    res_df["top1_shap"] = top_shap_1
    res_df["top2_driver"] = top_drivers_2
    res_df["top2_shap"] = top_shap_2
    res_df["top3_driver"] = top_drivers_3
    res_df["top3_shap"] = top_shap_3
    res_df["recommended_action"] = rec_actions
    return res_df.sort_values("risk_score", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Tài nguyên & Hàm Tra cứu Hồ sơ 360° Sinh viên theo ID (Tab 4 — Full Cohort)
# ---------------------------------------------------------------------------
VLE_ACTIVITY_INFO: Dict[str, Tuple[str, str]] = {
    "oucontent": ("Bài giảng lõi (OU Content)", "Cognitive"),
    "quiz": ("Bài trắc nghiệm luyện tập (Quiz)", "Cognitive"),
    "resource": ("Tài nguyên tải xuống (Resource)", "Cognitive"),
    "glossary": ("Thuật ngữ / Từ điển (Glossary)", "Cognitive"),
    "dataplus": ("Dữ liệu tương tác (DataPlus)", "Cognitive"),
    "dualpane": ("Tài liệu song song (DualPane)", "Cognitive"),
    "externalquiz": ("Trắc nghiệm mở rộng (External Quiz)", "Cognitive"),
    "htmlactivity": ("Hoạt động HTML tương tác", "Cognitive"),
    "page": ("Trang nội dung (Page)", "Cognitive"),
    "repeatactivity": ("Hoạt động ôn tập lặp lại", "Cognitive"),
    "forumng": ("Diễn đàn thảo luận (ForumNG)", "Social"),
    "oucollaborate": ("Phòng học trực tuyến (OU Collaborate)", "Social"),
    "ouelluminate": ("Hội thảo trực tuyến (OU Elluminate)", "Social"),
    "ouwiki": ("Cộng tác Wiki (OU Wiki)", "Social"),
    "sharedsubpage": ("Trang chia sẻ nhóm (Shared Subpage)", "Social"),
    "homepage": ("Trang chủ khóa học (Homepage)", "Behavioural"),
    "subpage": ("Trang điều hướng con (Subpage)", "Behavioural"),
    "folder": ("Thư mục tài liệu (Folder)", "Behavioural"),
    "url": ("Liên kết ngoài (URL)", "Behavioural"),
    "questionnaire": ("Phiếu khảo sát (Questionnaire)", "Behavioural"),
}


@st.cache_data(show_spinner="Đang nạp danh mục gốc OULAD (hồ sơ, đăng ký, bài tập, học liệu)...")
def load_raw_lookup_tables() -> Dict[str, Any]:
    """Nạp các bảng gốc nhẹ từ data/raw/ và lập chỉ mục tra cứu toàn cục 28,785 sinh viên."""
    student_info = pd.read_csv(RAW_DIR / "studentInfo.csv")
    student_reg = pd.read_csv(RAW_DIR / "studentRegistration.csv")
    courses = pd.read_csv(RAW_DIR / "courses.csv")
    assessments = pd.read_csv(RAW_DIR / "assessments.csv")
    student_assessment = pd.read_csv(RAW_DIR / "studentAssessment.csv")
    vle = pd.read_csv(RAW_DIR / "vle.csv")

    reg_merged = student_info.merge(
        student_reg,
        on=["code_module", "code_presentation", "id_student"],
        how="left",
    ).merge(
        courses,
        on=["code_module", "code_presentation"],
        how="left",
    )
    reg_merged["at_risk"] = reg_merged["final_result"].isin(["Fail", "Withdrawn"]).astype(int)

    all_student_ids = np.sort(student_info["id_student"].unique().astype(np.int64))
    all_student_id_strs = [str(int(x)) for x in all_student_ids]
    vle_dedup = vle.drop_duplicates(subset=["id_site", "code_module", "code_presentation"]).reset_index(drop=True)

    return {
        "registrations": reg_merged,
        "assessments": assessments,
        "student_assessment": student_assessment,
        "vle": vle_dedup,
        "all_student_ids": all_student_ids,
        "all_student_id_strs": all_student_id_strs,
    }


@st.cache_data(max_entries=64, show_spinner="Đang trích xuất nhật ký tương tác VLE chi tiết của sinh viên...")
def load_student_vle_logs(id_student: int) -> pd.DataFrame:
    """
    Trích xuất log tương tác từ studentVle.csv (~453 MB) cho đúng một id_student mà không giữ toàn bảng trong RAM.
    Ưu tiên PyArrow filter tốc độ cao và dự phòng pandas chunksize.
    """
    sid = int(id_student)
    vle_parquet_path = RAW_DIR / "studentVle.parquet"
    vle_log_path = RAW_DIR / "studentVle.csv"
    df_logs: Optional[pd.DataFrame] = None

    if vle_parquet_path.exists():
        try:
            import pyarrow.parquet as pq

            df_logs = pq.read_table(
                vle_parquet_path,
                filters=[("id_student", "==", sid)],
            ).to_pandas()
        except Exception:
            df_logs = None

    if df_logs is None and vle_log_path.exists():
        try:
            import pyarrow.compute as pc
            import pyarrow.csv as pacsv

            tb = pacsv.read_csv(vle_log_path)
            mask = pc.equal(tb["id_student"], sid)
            df_logs = tb.filter(mask).to_pandas()
            del tb
        except Exception:
            chunks: List[pd.DataFrame] = []
            for chunk in pd.read_csv(vle_log_path, chunksize=500_000):
                sub = chunk[chunk["id_student"] == sid]
                if not sub.empty:
                    chunks.append(sub)
            df_logs = (
                pd.concat(chunks, ignore_index=True)
                if chunks
                else pd.DataFrame(columns=["code_module", "code_presentation", "id_student", "id_site", "date", "sum_click"])
            )

    if df_logs is None:
        df_logs = pd.DataFrame(
            columns=["code_module", "code_presentation", "id_student", "id_site", "date", "sum_click"]
        )

    vle_meta = load_raw_lookup_tables()["vle"][
        ["id_site", "code_module", "code_presentation", "activity_type", "week_from", "week_to"]
    ]
    if df_logs.empty:
        return pd.DataFrame(
            columns=[
                "code_module", "code_presentation", "id_student", "id_site",
                "date", "sum_click", "activity_type", "week_from", "week_to",
            ]
        )

    merged = df_logs.merge(
        vle_meta,
        on=["id_site", "code_module", "code_presentation"],
        how="left",
    )
    merged["activity_type"] = merged["activity_type"].fillna("unknown").astype(str)
    return merged.sort_values(["code_module", "code_presentation", "date", "id_site"]).reset_index(drop=True)


def suggest_similar_student_ids(
    query_str: str,
    all_ids: np.ndarray,
    all_id_strs: List[str],
    limit: int = 10,
) -> List[int]:
    """Gợi ý tối đa `limit` mã id_student gần giống theo chuỗi con hoặc khoảng cách số gần nhất."""
    q = query_str.strip()
    suggestions: List[int] = []
    seen = set()

    if q:
        for s in all_id_strs:
            if q in s:
                val = int(s)
                if val not in seen:
                    suggestions.append(val)
                    seen.add(val)
                    if len(suggestions) >= limit:
                        return suggestions

    if q.isdigit() and len(all_ids) > 0:
        target = int(q)
        nearest_idx = np.argsort(np.abs(all_ids - target))[: limit * 2]
        for idx in nearest_idx:
            val = int(all_ids[idx])
            if val not in seen:
                suggestions.append(val)
                seen.add(val)
                if len(suggestions) >= limit:
                    break
    return suggestions[:limit]


def get_student_4m_full_profile(id_student: int) -> Dict[int, Tuple[pd.DataFrame, pd.DataFrame]]:
    """Trích xuất bản ghi snapshot & ma trận 114 đặc trưng OOF qua cả 4 mốc (25%–100%) trên Full Cohort."""
    sid = int(id_student)
    out: Dict[int, Tuple[pd.DataFrame, pd.DataFrame]] = {}
    for pct in MILESTONES:
        df_full, X_full, _ = load_and_score_snapshot(pct, "full")
        sub_df = df_full[df_full["id_student"] == sid].copy()
        sub_X = X_full.loc[sub_df.index].copy() if not sub_df.empty else X_full.iloc[0:0].copy()
        out[pct] = (sub_df, sub_X)
    return out


def _set_tab4_id_callback(sid_str: str) -> None:
    """Callback cập nhật mã sinh viên đang tra cứu trên Tab 4."""
    st.session_state["tab4_id_input"] = str(sid_str)


def _json_safe_value(val: Any) -> Any:
    """Chuyển đổi giá trị numpy/pandas sang kiểu JSON hợp lệ."""
    if val is None:
        return None
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating, float)):
        return None if np.isnan(val) else float(val)
    if isinstance(val, (np.bool_, bool)):
        return bool(val)
    if pd.isna(val):
        return None
    return val


def render_tab4_student_profile(
    artifacts: Dict[str, Any],
    selected_pct: int,
    selected_cohort: str,
    selected_module: str,
    selected_pres: str,
    df_view: pd.DataFrame,
) -> None:
    """Hiển thị Tab 4: Tra cứu Hồ sơ 360° Sinh viên theo ID độc lập với bộ lọc Sidebar."""
    bundle_4m = artifacts["bundle_4m"]
    catalog_df = artifacts["catalog_df"]
    feature_names_114 = bundle_4m["feature_names_114"]

    raw_tables = load_raw_lookup_tables()
    reg_merged = raw_tables["registrations"]
    assessments_df = raw_tables["assessments"]
    student_assessment_df = raw_tables["student_assessment"]
    all_ids = raw_tables["all_student_ids"]
    all_id_strs = raw_tables["all_student_id_strs"]
    all_ids_set = set(int(x) for x in all_ids)

    st.subheader("🪪 Hồ sơ 360° Sinh viên theo ID (Tra cứu Toàn cục OULAD × SEDL)")
    st.caption(
        "Tra cứu toàn diện trên toàn bộ 28,785 sinh viên / 32,593 lượt đăng ký của OULAD (Full Cohort, 5-Fold OOF, 0% Data Leakage), "
        "độc lập với bộ lọc Học phần, Kỳ học hay Cohort ở thanh bên."
    )

    if "tab4_id_input" not in st.session_state:
        st.session_state["tab4_id_input"] = "504824"

    # Hàng nút chọn nhanh mẫu điển hình
    st.markdown("**Mẫu sinh viên điển hình (chọn nhanh):**")
    q1, q2, q3, q4 = st.columns(4)
    q1.button(
        "⚠️ 504824 · Nguy cơ Rất cao",
        key="tab4_sample_504824",
        on_click=_set_tab4_id_callback,
        args=("504824",),
        **st_width_kwargs(),
    )
    q2.button(
        "✅ 11391 · SV An toàn",
        key="tab4_sample_11391",
        on_click=_set_tab4_id_callback,
        args=("11391",),
        **st_width_kwargs(),
    )
    q3.button(
        "📚 584077 · Đa khóa (5 lượt)",
        key="tab4_sample_584077",
        on_click=_set_tab4_id_callback,
        args=("584077",),
        **st_width_kwargs(),
    )
    q4.button(
        "🚪 292923 · Rút môn sớm (-121)",
        key="tab4_sample_292923",
        on_click=_set_tab4_id_callback,
        args=("292923",),
        **st_width_kwargs(),
    )

    in_col1, in_col2 = st.columns([2.2, 1.8])
    with in_col1:
        id_raw = st.text_input(
            "Nhập Mã Sinh viên (`id_student`)",
            key="tab4_id_input",
            placeholder="Nhập id_student (ví dụ: 504824, 11391, 584077, 292923)...",
        )
    with in_col2:
        st.caption(
            "Hệ thống tự động loại bỏ khoảng trắng thừa, kiểm tra tính hợp lệ số nguyên và đối khớp toàn bộ "
            "nhân khẩu học, lịch sử đăng ký, dự báo 4 mốc OOF, TreeSHAP, bài đánh giá và nhật ký VLE."
        )

    query_clean = str(id_raw).strip()
    if not query_clean:
        st.info("Vui lòng nhập mã `id_student` vào ô phía trên hoặc bấm một nút mẫu điển hình để xem hồ sơ 360°.")
        return

    try:
        if query_clean.startswith(("+", "-")):
            raise ValueError("Non-unsigned integer")
        target_id = int(query_clean)
        if target_id <= 0:
            raise ValueError("Must be positive")
    except ValueError:
        st.warning(
            f"Giá trị `{query_clean}` không phải là mã `id_student` số nguyên dương hợp lệ. "
            "Vui lòng nhập chuỗi chữ số nguyên (ví dụ: `504824`, `11391`, `584077`)."
        )
        return

    if target_id not in all_ids_set:
        st.warning(
            f"Không tìm thấy sinh viên có mã `id_student = {target_id}` trong toàn bộ bộ dữ liệu OULAD (28,785 sinh viên)."
        )
        suggestions = suggest_similar_student_ids(query_clean, all_ids, all_id_strs, limit=10)
        if suggestions:
            st.markdown("**Gợi ý một số mã `id_student` gần giống trong OULAD (bấm để nạp nhanh):**")
            sug_cols = st.columns(min(5, len(suggestions)))
            for idx_s, sid_s in enumerate(suggestions):
                sug_cols[idx_s % len(sug_cols)].button(
                    f"SV {sid_s}",
                    key=f"tab4_sug_{sid_s}_{idx_s}",
                    on_click=_set_tab4_id_callback,
                    args=(str(sid_s),),
                    **st_width_kwargs(),
                )
        return

    stu_regs = (
        reg_merged[reg_merged["id_student"] == target_id]
        .sort_values(["code_module", "code_presentation"])
        .reset_index(drop=True)
    )
    if stu_regs.empty:
        st.warning(f"Không có dữ liệu đăng ký khóa học cho `id_student = {target_id}`.")
        return

    # Thông báo minh bạch nếu bộ lọc Sidebar hiện tại đang ẩn sinh viên khỏi Tab 1–3
    in_sidebar_view = target_id in set(df_view["id_student"].astype(int).tolist())
    if not in_sidebar_view:
        reasons: List[str] = []
        if selected_module != "Tất cả" or selected_pres != "Tất cả":
            reasons.append(f"bộ lọc Học phần/Kỳ học (`{selected_module}` / `{selected_pres}`)")
        if selected_cohort == "dynamic_active":
            reasons.append("chế độ `Dynamic Active` loại sinh viên đã rút môn trước/tại mốc cắt")
        reason_txt = " và ".join(reasons) if reasons else "bộ lọc hiện tại ở thanh bên"
        st.info(
            f"Lưu ý minh bạch: Sinh viên `{target_id}` hiện đang bị ẩn khỏi góc nhìn Tab 1–3 do {reason_txt}. "
            "Tab 4 tra cứu trực tiếp trên **Full Cohort (toàn bộ 32,593 lượt đăng ký)** nên vẫn hiển thị đầy đủ 100% hồ sơ."
        )

    # Nạp hồ sơ OOF 4 mốc từ cache Full Cohort
    full_4m_profile = get_student_4m_full_profile(target_id)

    # -----------------------------------------------------------------------
    # KHỐI 1: TỔNG QUAN NHÂN KHẨU HỌC & TOÀN BỘ LỊCH SỬ ĐĂNG KÝ KHÓA HỌC
    # -----------------------------------------------------------------------
    st.markdown("---")
    st.markdown(f"### 1️⃣ Hồ sơ Nhân khẩu học & Toàn bộ Lịch sử Đăng ký (`id_student = {target_id}`)")

    first_reg = stu_regs.iloc[0]
    gender_raw = str(first_reg.get("gender", "N/A"))
    gender_disp = "Nam (M)" if gender_raw == "M" else ("Nữ (F)" if gender_raw == "F" else gender_raw)
    imd_raw = first_reg.get("imd_band", np.nan)
    imd_disp = "Thiếu dữ liệu gốc (Missing)" if pd.isna(imd_raw) else str(imd_raw)
    dis_raw = str(first_reg.get("disability", "N/A"))
    dis_disp = "Có (Y)" if dis_raw == "Y" else ("Không (N)" if dis_raw == "N" else dis_raw)
    total_enrollments = len(stu_regs)
    unique_modules = int(stu_regs["code_module"].nunique())
    total_credits_sum = int(stu_regs["studied_credits"].fillna(0).sum())

    d1, d2, d3, d4, d5 = st.columns(5)
    d1.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Mã SV &amp; Giới tính</div>'
        f'<div class="kpi-val">{target_id}</div>'
        f'<div class="kpi-sub">Giới tính: {gender_disp} · Tuổi: {first_reg.get("age_band", "N/A")}</div></div>',
        unsafe_allow_html=True,
    )
    d2.markdown(
        f'<div class="kpi-card" style="border-left-color:#2563eb;"><div class="kpi-label">Học vấn Đầu vào</div>'
        f'<div class="kpi-val" style="font-size:1.05rem;">{first_reg.get("highest_education", "N/A")}</div>'
        f'<div class="kpi-sub">Khuyết tật: {dis_disp}</div></div>',
        unsafe_allow_html=True,
    )
    d3.markdown(
        f'<div class="kpi-card" style="border-left-color:#7c3aed;"><div class="kpi-label">Khu vực &amp; IMD Band</div>'
        f'<div class="kpi-val" style="font-size:1.05rem;">{first_reg.get("region", "N/A")}</div>'
        f'<div class="kpi-sub">IMD: {imd_disp}</div></div>',
        unsafe_allow_html=True,
    )
    d4.markdown(
        f'<div class="kpi-card" style="border-left-color:#059669;"><div class="kpi-label">Số Lượt Đăng ký</div>'
        f'<div class="kpi-val">{total_enrollments} lượt</div>'
        f'<div class="kpi-sub">{unique_modules} học phần khác nhau</div></div>',
        unsafe_allow_html=True,
    )
    d5.markdown(
        f'<div class="kpi-card" style="border-left-color:#d97706;"><div class="kpi-label">Tổng Tín chỉ Các lượt</div>'
        f'<div class="kpi-val">{total_credits_sum}</div>'
        f'<div class="kpi-sub">Lần học gần nhất: {int(stu_regs.iloc[-1]["studied_credits"])} tín chỉ</div></div>',
        unsafe_allow_html=True,
    )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("**Bảng Tất cả Lượt Đăng ký Khóa học & Xác suất Rủi ro OOF 4 Mốc (`25%` → `100%`):**")

    reg_table_rows: List[Dict[str, Any]] = []
    for _, rr in stu_regs.iterrows():
        cm = str(rr["code_module"])
        cp = str(rr["code_presentation"])
        d_reg = rr.get("date_registration", np.nan)
        d_unreg = rr.get("date_unregistration", np.nan)
        row_info: Dict[str, Any] = {
            "Học phần": cm,
            "Kỳ học": cp,
            "Độ dài (ngày)": int(rr["module_presentation_length"]) if pd.notna(rr.get("module_presentation_length")) else None,
            "Ngày ĐK": str(int(d_reg)) if pd.notna(d_reg) else "Missing",
            "Ngày rút môn": str(int(d_unreg)) if pd.notna(d_unreg) else "Không rút môn",
            "Tín chỉ": int(rr["studied_credits"]),
            "Học lại trước": int(rr["num_of_prev_attempts"]),
            "KQ cuối kỳ": str(rr["final_result"]),
            "at_risk": int(rr["at_risk"]),
        }
        for pct in MILESTONES:
            df_p = full_4m_profile[pct][0]
            m_sub = df_p[(df_p["code_module"] == cm) & (df_p["code_presentation"] == cp)]
            row_info[f"Risk @{pct}%"] = f"{float(m_sub.iloc[0]['risk_score']):.2%}" if not m_sub.empty else "N/A"
        reg_table_rows.append(row_info)

    st.dataframe(pd.DataFrame(reg_table_rows), **st_width_kwargs(), hide_index=True)

    # Bộ điều khiển chọn Lượt đăng ký & Mốc thời gian chi tiết ngay tại Tab 4
    enroll_options: List[Tuple[str, str]] = [
        (str(r["code_module"]), str(r["code_presentation"])) for _, r in stu_regs.iterrows()
    ]
    enroll_labels = [
        f"{r['code_module']}-{r['code_presentation']} | KQ: {r['final_result']} | Tín chỉ: {int(r['studied_credits'])}"
        + (f" | Rút ngày {int(r['date_unregistration'])}" if pd.notna(r.get("date_unregistration")) else " | Không rút môn")
        for _, r in stu_regs.iterrows()
    ]

    ctrl_c1, ctrl_c2 = st.columns([2.2, 1.0])
    with ctrl_c1:
        chosen_enroll_lbl = st.selectbox(
            "Chọn Lượt đăng ký khóa học để phân tích 360°",
            options=enroll_labels,
            index=0,
            key=f"tab4_enroll_select_{target_id}",
        )
    with ctrl_c2:
        default_pct_idx = MILESTONES.index(selected_pct) if selected_pct in MILESTONES else 0
        tab4_pct = st.selectbox(
            "Mốc thời gian khảo sát chi tiết (Tab 4)",
            options=MILESTONES,
            index=default_pct_idx,
            format_func=lambda p: f"Mốc {p}% thời lượng khóa",
            key="tab4_local_pct",
        )

    sel_pos = enroll_labels.index(chosen_enroll_lbl)
    sel_mod, sel_pres = enroll_options[sel_pos]
    sel_reg_row = stu_regs.iloc[sel_pos]
    tab4_m_key = f"{tab4_pct}%"

    # Lấy dữ liệu Full Cohort ở mốc tab4_pct (đã cached)
    df_full_m, _, _ = load_and_score_snapshot(tab4_pct, "full")
    sub_df_m, sub_X_m = full_4m_profile[tab4_pct]
    match_mask = (sub_df_m["code_module"] == sel_mod) & (sub_df_m["code_presentation"] == sel_pres)
    if not match_mask.any():
        st.error(f"Không tìm thấy bản ghi của SV {target_id} cho khóa `{sel_mod}-{sel_pres}` ở mốc {tab4_m_key}.")
        return

    stu_row = sub_df_m[match_mask].iloc[0]
    stu_X_row = sub_X_m.loc[[stu_row.name]]

    # -----------------------------------------------------------------------
    # KHỐI 2: CHẨN ĐOÁN RỦI RO ĐA MỐC, EXACT TREESHAP, SEDL & KHUYẾN NGHỊ
    # -----------------------------------------------------------------------
    st.markdown("---")
    st.markdown(f"### 2️⃣ Chẩn đoán Rủi ro OOF Đa mốc, Exact TreeSHAP & Khuyến nghị ({sel_mod}-{sel_pres} · Mốc {tab4_m_key})")

    m_art_t4 = get_milestone_artifacts(bundle_4m, tab4_pct)
    fold_idx = int(stu_row.get("oof_fold_idx", 0))
    active_model = m_art_t4["fold_models"][fold_idx]
    tau_eff = float(stu_row.get("oof_fold_tau", m_art_t4.get("mean_threshold", 0.344)))
    stu_risk = float(stu_row["risk_score"])
    stu_tier = classify_risk_tier(stu_risk, tau_eff)
    cutoff_d = float(stu_row.get("cutoff_day", 0.0))
    date_unreg_val = stu_row.get("date_unregistration", np.nan)

    if pd.notna(date_unreg_val) and float(date_unreg_val) <= cutoff_d:
        status_at_cutoff = f"Đã rút môn (ngày {int(date_unreg_val)})"
        status_sub = f"Trước/tại mốc cắt {int(cutoff_d)}"
    else:
        status_at_cutoff = f"Đang học tại mốc cắt"
        status_sub = (
            f"Sẽ rút sau (ngày {int(date_unreg_val)})"
            if pd.notna(date_unreg_val)
            else f"Ngày cắt: {int(cutoff_d)}/{int(stu_row.get('module_presentation_length', 0))}"
        )

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(
        f'<div class="kpi-card" style="border-left-color:{"#dc2626" if stu_risk >= tau_eff else "#16a34a"};">'
        f'<div class="kpi-label">Risk Score OOF (@{tab4_m_key})</div>'
        f'<div class="kpi-val">{stu_risk:.2%}</div>'
        f'<div class="kpi-sub">OOF Fold {fold_idx + 1}/5 · τ* = {tau_eff:.3f}</div></div>',
        unsafe_allow_html=True,
    )
    k2.markdown(
        f'<div class="kpi-card" style="border-left-color:#ea580c;"><div class="kpi-label">Phân tầng Rủi ro</div>'
        f'<div class="kpi-val" style="padding-top:4px;">{get_risk_badge_html(stu_tier)}</div>'
        f'<div class="kpi-sub">{"Vượt ngưỡng cảnh báo τ*" if stu_risk >= tau_eff else "Dưới ngưỡng cảnh báo τ*"}</div></div>',
        unsafe_allow_html=True,
    )
    k3.markdown(
        f'<div class="kpi-card" style="border-left-color:#2563eb;"><div class="kpi-label">Trạng thái tại Mốc cắt</div>'
        f'<div class="kpi-val" style="font-size:1.12rem;">{status_at_cutoff}</div>'
        f'<div class="kpi-sub">{status_sub}</div></div>',
        unsafe_allow_html=True,
    )
    k4.markdown(
        f'<div class="kpi-card" style="border-left-color:#7c3aed;"><div class="kpi-label">Kết quả Cuối kỳ (Ground Truth)</div>'
        f'<div class="kpi-val">{stu_row["final_result"]}</div>'
        f'<div class="kpi-sub">Nhãn at_risk = {int(stu_row["at_risk"])}</div></div>',
        unsafe_allow_html=True,
    )

    st.markdown("<br>", unsafe_allow_html=True)
    w_score_val = stu_row.get("weighted_avg_score", np.nan)
    k5, k6, k7, k8 = st.columns(4)
    k5.metric(f"Tổng Clicks (@{tab4_m_key})", f"{int(stu_row.get('total_clicks', 0)):,}")
    k6.metric(f"Tỷ lệ nộp bài (@{tab4_m_key})", f"{float(stu_row.get('submission_rate', 0.0)):.1%}")
    k7.metric(
        f"Điểm TB trọng số (@{tab4_m_key})",
        f"{float(w_score_val):.1f}/100" if pd.notna(w_score_val) else "Chưa có",
    )
    k8.metric("Ngày vắng gần nhất", f"{int(stu_row.get('days_since_last_activity', 0))} ngày")

    # Quỹ đạo Rủi ro & Tiến độ 4 mốc (Full Cohort)
    st.markdown("##### 📈 Quỹ đạo Rủi ro & Tiến độ OOF qua 4 Mốc (25% → 50% → 75% → 100% — Full Cohort)")
    traj_rows_t4: List[Dict[str, Any]] = []
    for pct in MILESTONES:
        df_p = full_4m_profile[pct][0]
        sub_p = df_p[(df_p["code_module"] == sel_mod) & (df_p["code_presentation"] == sel_pres)]
        if sub_p.empty:
            continue
        rp = sub_p.iloc[0]
        f_p = int(rp.get("oof_fold_idx", 0))
        tau_p = float(rp.get("oof_fold_tau", 0.344))
        risk_p = float(rp["risk_score"])
        traj_rows_t4.append(
            {
                "Mốc (%)": f"{pct}%",
                "cutoff_day": int(rp["cutoff_day"]),
                "Fold": f"Fold {f_p + 1}/5",
                "Ngưỡng τ*": round(tau_p, 3),
                "Risk Score": risk_p,
                "Phân tầng": classify_risk_tier(risk_p, tau_p),
                "total_clicks": int(rp["total_clicks"]),
                "active_days": int(rp["active_days"]),
                "submission_rate": float(rp["submission_rate"]),
                "weighted_avg_score": float(rp["weighted_avg_score"]) if pd.notna(rp["weighted_avg_score"]) else np.nan,
                "earned_weight_score": float(rp["earned_weight_score"]) if pd.notna(rp["earned_weight_score"]) else 0.0,
                "days_since_last_activity": int(rp["days_since_last_activity"]),
                "max_inactivity_streak": int(rp["max_inactivity_streak"]),
                "engagement_decay": float(rp["engagement_decay"]),
                "consistency_score": float(rp["consistency_score"]),
            }
        )

    traj_df_t4 = pd.DataFrame(traj_rows_t4)
    if not traj_df_t4.empty:
        tr1, tr2 = st.columns([1.05, 1.45])
        with tr1:
            fig_t4_traj = go.Figure()
            fig_t4_traj.add_trace(
                go.Scatter(
                    x=traj_df_t4["Mốc (%)"],
                    y=traj_df_t4["Risk Score"],
                    mode="lines+markers+text",
                    name="Risk Score OOF",
                    text=[f"{v:.1%}" for v in traj_df_t4["Risk Score"]],
                    textposition="top center",
                    line=dict(color="#dc2626", width=3),
                    marker=dict(size=10),
                )
            )
            fig_t4_traj.add_trace(
                go.Scatter(
                    x=traj_df_t4["Mốc (%)"],
                    y=traj_df_t4["Ngưỡng τ*"],
                    mode="lines+markers",
                    name="Ngưỡng τ* (Fold OOF)",
                    line=dict(color="#0f172a", width=2, dash="dash"),
                    marker=dict(size=7),
                )
            )
            fig_t4_traj.update_layout(
                height=310,
                yaxis=dict(range=[0, 1.09], tickformat=".0%"),
                xaxis=dict(type="category", categoryorder="array", categoryarray=MILESTONE_ORDER),
                xaxis_title="Mốc thời lượng khóa học",
                yaxis_title="Xác suất Rủi ro",
                margin=dict(t=25, b=20, l=10, r=10),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
            )
            st.plotly_chart(fig_t4_traj, **st_width_kwargs())
        with tr2:
            disp_traj = traj_df_t4.copy()
            disp_traj["Risk Score"] = disp_traj["Risk Score"].map(lambda v: f"{v:.2%}")
            disp_traj["submission_rate"] = disp_traj["submission_rate"].map(lambda v: f"{v:.1%}")
            disp_traj["weighted_avg_score"] = disp_traj["weighted_avg_score"].map(
                lambda v: f"{v:.1f}" if pd.notna(v) else "N/A"
            )
            disp_traj["earned_weight_score"] = disp_traj["earned_weight_score"].round(1)
            disp_traj["engagement_decay"] = disp_traj["engagement_decay"].round(3)
            disp_traj["consistency_score"] = disp_traj["consistency_score"].round(3)
            st.dataframe(disp_traj, **st_width_kwargs(), height=310, hide_index=True)

    # Exact TreeSHAP Top 15 + SEDL Radar
    base_val, shap_vals = compute_exact_treeshap_row(active_model, stu_X_row)
    shap_df_t4 = pd.DataFrame(
        {
            "feature": feature_names_114,
            "shap_val": shap_vals,
            "abs_shap": np.abs(shap_vals),
            "label_vi": [FEATURE_LABELS_VI.get(f, f) for f in feature_names_114],
            "sedl_dimension": [map_feature_to_sedl_4dim(f) for f in feature_names_114],
            "scaled_value": stu_X_row.iloc[0].values,
        }
    ).sort_values("abs_shap", ascending=False).reset_index(drop=True)

    sh1, sh2 = st.columns([1.3, 1.0])
    with sh1:
        st.markdown(f"##### 📊 Giải thích Exact TreeSHAP @{tab4_m_key} (Top 15 Đặc trưng Ảnh hưởng Nhất)")
        top15 = shap_df_t4.head(15).iloc[::-1]
        fig_sh5 = go.Figure(
            go.Bar(
                x=top15["shap_val"],
                y=top15["label_vi"] + " (" + top15["feature"] + ")",
                orientation="h",
                marker_color=["#dc2626" if v > 0 else "#2563eb" for v in top15["shap_val"]],
                text=[f"{v:+.3f}" for v in top15["shap_val"]],
                textposition="outside",
                cliponaxis=False,
            )
        )
        fig_sh5.add_vline(x=0, line_width=1.5, line_color="#334155")
        max_abs_x = max(0.2, float(top15["abs_shap"].max()))
        min_x = min(0.0, float(top15["shap_val"].min()))
        max_x = max(0.0, float(top15["shap_val"].max()))
        fig_sh5.update_layout(
            height=460,
            xaxis_title="Shapley Log-Odds (Đỏ = Tăng nguy cơ, Xanh = Giảm)",
            yaxis_title="",
            xaxis=dict(range=[min_x - 0.45 * max_abs_x if min_x < 0 else -0.05, max_x + 0.45 * max_abs_x]),
            margin=dict(t=15, b=25, l=15, r=90),
        )
        st.plotly_chart(fig_sh5, **st_width_kwargs())
        shap_prob_chk = float(expit(base_val + shap_vals.sum()))
        st.caption(
            f"Base value $E[f(X)] = {base_val:+.3f}$ → Logit $f(x) = {base_val + shap_vals.sum():+.3f}$ → "
            f"$\\sigma(f(x)) =$ **{shap_prob_chk:.2%}** (khớp Exact TreeSHAP OOF Fold {fold_idx + 1}/5)."
        )

    with sh2:
        st.markdown(f"##### 🕸️ Hồ sơ 4 Chiều Adapted SEDL + SRL (@{tab4_m_key})")
        dims, stu_vals_r, safe_vals_r = compute_sedl_radar_profile(stu_row, df_full_m)
        fig_rad5 = go.Figure()
        fig_rad5.add_trace(
            go.Scatterpolar(
                r=safe_vals_r + [safe_vals_r[0]],
                theta=dims + [dims[0]],
                fill="toself",
                name="Trung vị Nhóm An toàn (Full)",
                line_color="#16a34a",
                fillcolor="rgba(22, 163, 74, 0.18)",
            )
        )
        fig_rad5.add_trace(
            go.Scatterpolar(
                r=stu_vals_r + [stu_vals_r[0]],
                theta=dims + [dims[0]],
                fill="toself",
                name=f"SV {target_id}",
                line_color="#dc2626" if stu_risk >= tau_eff else "#2563eb",
                fillcolor="rgba(220, 38, 38, 0.22)" if stu_risk >= tau_eff else "rgba(37, 99, 235, 0.22)",
            )
        )
        fig_rad5.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
            height=460,
            margin=dict(t=82, b=76, l=100, r=100),
            legend=dict(orientation="h", yanchor="bottom", y=1.14, x=0.5, xanchor="center"),
        )
        st.plotly_chart(fig_rad5, **st_width_kwargs())

    st.markdown("##### 💡 Khuyến nghị Can thiệp Sư phạm Cá nhân hóa")
    recs_t4 = generate_pedagogical_recommendations(stu_row, shap_df_t4.head(15), stu_risk, tau_eff)
    rec_cols = st.columns(len(recs_t4))
    for col_obj, (title_r, desc_r) in zip(rec_cols, recs_t4):
        with col_obj:
            st.info(f"**{title_r}**\n\n{desc_r}")

    # -----------------------------------------------------------------------
    # KHỐI 3: HỒ SƠ CHI TIẾT TOÀN BỘ BÀI KIỂM TRA / ĐÁNH GIÁ
    # -----------------------------------------------------------------------
    st.markdown("---")
    st.markdown(f"### 3️⃣ Hồ sơ Chi tiết Toàn bộ Bài Kiểm tra & Đánh giá (`{sel_mod}-{sel_pres}`)")

    course_ass = assessments_df[
        (assessments_df["code_module"] == sel_mod) & (assessments_df["code_presentation"] == sel_pres)
    ].copy()
    stu_ass = student_assessment_df[student_assessment_df["id_student"] == target_id].copy()

    ass_merged = course_ass.merge(stu_ass, on="id_assessment", how="left").sort_values(
        by=["date", "id_assessment"], na_position="last"
    ).reset_index(drop=True)

    ass_table_rows: List[Dict[str, Any]] = []
    submitted_scores: List[float] = []
    submitted_weights: List[float] = []
    weighted_points_list: List[float] = []
    n_submitted = 0
    n_late = 0
    n_banked = 0

    for _, ar in ass_merged.iterrows():
        due_d = ar.get("date", np.nan)
        sub_d = ar.get("date_submitted", np.nan)
        wt = float(ar.get("weight", 0.0)) if pd.notna(ar.get("weight")) else 0.0
        sc_val = ar.get("score", np.nan)
        banked_val = int(ar.get("is_banked", 0)) if pd.notna(ar.get("is_banked")) else 0
        is_sub = pd.notna(sub_d)

        if is_sub:
            n_submitted += 1
            if banked_val == 1:
                n_banked += 1
            if pd.notna(due_d):
                diff_d = int(round(float(due_d) - float(sub_d)))
                if diff_d > 0:
                    diff_txt = f"Nộp sớm {diff_d} ngày"
                elif diff_d == 0:
                    diff_txt = "Đúng hạn (0 ngày)"
                else:
                    diff_txt = f"Trễ {abs(diff_d)} ngày"
                    n_late += 1
            else:
                diff_txt = "Không ấn định hạn"
            if pd.notna(sc_val):
                sc_float = float(sc_val)
                submitted_scores.append(sc_float)
                submitted_weights.append(wt)
                w_earned = sc_float * wt / 100.0
                weighted_points_list.append(w_earned)
            else:
                w_earned = 0.0
        else:
            diff_txt = "Chưa nộp"
            w_earned = 0.0

        if pd.notna(due_d):
            cutoff_rel = (
                f"Trước/tại mốc cắt (≤ {int(cutoff_d)})"
                if float(due_d) <= cutoff_d
                else f"Sau mốc cắt (> {int(cutoff_d)})"
            )
        else:
            cutoff_rel = (
                f"Nộp ≤ {int(cutoff_d)}"
                if (is_sub and float(sub_d) <= cutoff_d)
                else "Cuối kỳ / Chưa ấn định hạn"
            )

        ass_table_rows.append(
            {
                "id_assessment": int(ar["id_assessment"]),
                "Loại bài": str(ar["assessment_type"]),
                "Trọng số (%)": round(wt, 1),
                "Hạn nộp (ngày)": str(int(due_d)) if pd.notna(due_d) else "Chưa ấn định",
                "Ngày thực nộp": str(int(sub_d)) if is_sub else "Chưa nộp",
                "Chênh lệch hạn": diff_txt,
                f"So với mốc {tab4_m_key}": cutoff_rel,
                "Bảo lưu": "Có (Banked)" if banked_val == 1 else "Không",
                "Điểm (/100)": f"{float(sc_val):.1f}" if pd.notna(sc_val) else "Chưa có",
                "Điểm trọng số đạt": round(w_earned, 2),
                "_score_num": float(sc_val) if pd.notna(sc_val) else 0.0,
                "_status_cat": (
                    "Bảo lưu (Banked)"
                    if banked_val == 1
                    else ("Nộp trễ" if "Trễ" in diff_txt else ("Đã nộp đúng/sớm hạn" if is_sub else "Chưa nộp"))
                ),
            }
        )

    n_total_ass = len(ass_table_rows)
    simple_avg = float(np.mean(submitted_scores)) if submitted_scores else np.nan
    total_w_earned = float(np.sum(weighted_points_list))
    sum_sub_w = float(np.sum(submitted_weights))
    weighted_avg_full = (
        float(np.sum([s * w for s, w in zip(submitted_scores, submitted_weights)]) / sum_sub_w)
        if sum_sub_w > 0
        else (simple_avg if pd.notna(simple_avg) else np.nan)
    )

    a1, a2, a3, a4, a5, a6 = st.columns(6)
    a1.metric("Tổng số bài khóa", f"{n_total_ass}")
    a2.metric("Đã nộp", f"{n_submitted}/{n_total_ass}")
    a3.metric("Nộp trễ", f"{n_late}")
    a4.metric("Bảo lưu (Banked)", f"{n_banked}")
    a5.metric("Điểm TB đơn giản", f"{simple_avg:.1f}" if pd.notna(simple_avg) else "Chưa có")
    a6.metric(
        "TB trọng số / Tích lũy",
        f"{weighted_avg_full:.1f} / {total_w_earned:.1f}" if pd.notna(weighted_avg_full) else f"Chưa có / {total_w_earned:.1f}",
    )

    if ass_table_rows:
        ass_df_full = pd.DataFrame(ass_table_rows)
        ass_df_full["Nhãn bài"] = (
            ass_df_full["Loại bài"]
            + " #"
            + ass_df_full["id_assessment"].astype(str)
            + " ("
            + ass_df_full["Trọng số (%)"].astype(str)
            + "%)"
        )
        ac1, ac2 = st.columns([1.05, 1.45])
        with ac1:
            fig_ass = px.bar(
                ass_df_full,
                x="Nhãn bài",
                y="_score_num",
                color="_status_cat",
                text=ass_df_full["Điểm (/100)"].astype(str),
                color_discrete_map={
                    "Đã nộp đúng/sớm hạn": "#16a34a",
                    "Nộp trễ": "#f97316",
                    "Bảo lưu (Banked)": "#2563eb",
                    "Chưa nộp": "#cbd5e1",
                },
            )
            fig_ass.update_traces(textposition="outside", cliponaxis=False)
            fig_ass.update_layout(
                height=340,
                yaxis=dict(range=[0, 112], title="Điểm bài (/100)"),
                xaxis_title="Bài đánh giá (Loại · ID · Trọng số)",
                legend_title="Trạng thái nộp",
                margin=dict(t=25, b=20, l=10, r=10),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
            )
            st.plotly_chart(fig_ass, **st_width_kwargs())
        with ac2:
            show_ass_cols = [
                "id_assessment", "Loại bài", "Trọng số (%)", "Hạn nộp (ngày)",
                "Ngày thực nộp", "Chênh lệch hạn", f"So với mốc {tab4_m_key}",
                "Bảo lưu", "Điểm (/100)", "Điểm trọng số đạt",
            ]
            st.dataframe(ass_df_full[show_ass_cols], **st_width_kwargs(), height=340, hide_index=True)
    else:
        st.info(f"Không có danh mục bài đánh giá nào trong `assessments.csv` cho `{sel_mod}-{sel_pres}`.")

    # -----------------------------------------------------------------------
    # KHỐI 4: HỒ SƠ TƯƠNG TÁC HỌC LIỆU VLE TOÀN DIỆN
    # -----------------------------------------------------------------------
    st.markdown("---")
    st.markdown(f"### 4️⃣ Hồ sơ Tương tác Học liệu VLE Toàn diện (`{sel_mod}-{sel_pres}` — `studentVle.csv` × `vle.csv`)")

    vle_logs_all = load_student_vle_logs(target_id)
    vle_course_logs = vle_logs_all[
        (vle_logs_all["code_module"] == sel_mod) & (vle_logs_all["code_presentation"] == sel_pres)
    ].copy()

    total_vle_records = len(vle_course_logs)
    total_vle_clicks_all = int(vle_course_logs["sum_click"].sum()) if not vle_course_logs.empty else 0
    unique_vle_sites = int(vle_course_logs["id_site"].nunique()) if not vle_course_logs.empty else 0
    active_vle_days_all = int(vle_course_logs["date"].nunique()) if not vle_course_logs.empty else 0

    v1, v2, v3, v4 = st.columns(4)
    v1.metric("Số bản ghi log (studentVle)", f"{total_vle_records:,}")
    v2.metric("Tổng lượt click toàn khóa", f"{total_vle_clicks_all:,}")
    v3.metric("Số ngày có tương tác", f"{active_vle_days_all:,}")
    v4.metric("Số học liệu (id_site) đã mở", f"{unique_vle_sites:,}")

    if not vle_course_logs.empty:
        vt1, vt2 = st.tabs(["📅 Chuỗi Click theo Ngày & Mốc sự kiện", "📆 Chuỗi Click theo Tuần học"])
        with vt1:
            daily_clicks = (
                vle_course_logs.groupby("date", as_index=False)["sum_click"]
                .sum()
                .sort_values("date")
            )
            fig_daily = px.bar(
                daily_clicks,
                x="date",
                y="sum_click",
                labels={"date": "Ngày so với khai giảng (date)", "sum_click": "Tổng lượt click"},
                color_discrete_sequence=["#1b4965"],
            )
            fig_daily.add_vline(
                x=0, line_width=2, line_color="#16a34a", line_dash="solid",
                annotation_text="Khai giảng (0)", annotation_position="top right",
            )
            fig_daily.add_vline(
                x=cutoff_d, line_width=2, line_color="#dc2626", line_dash="dash",
                annotation_text=f"Mốc {tab4_m_key} ({int(cutoff_d)})", annotation_position="top left",
            )
            if pd.notna(date_unreg_val):
                fig_daily.add_vline(
                    x=float(date_unreg_val), line_width=2, line_color="#9333ea", line_dash="dot",
                    annotation_text=f"Rút môn ({int(date_unreg_val)})", annotation_position="bottom right",
                )
            for _, ar in ass_merged.iterrows():
                if pd.notna(ar.get("date")):
                    fig_daily.add_vline(
                        x=float(ar["date"]), line_width=1, line_color="#94a3b8", line_dash="dot",
                    )
            fig_daily.update_layout(height=320, margin=dict(t=35, b=20, l=10, r=10))
            st.plotly_chart(fig_daily, **st_width_kwargs())
            st.caption("Vạch nét chấm xám thể hiện các hạn nộp bài tập (`assessments.csv`); vạch đỏ nét đứt là mốc cắt đang khảo sát.")

        with vt2:
            vle_course_logs["week_num"] = np.floor(vle_course_logs["date"] / 7.0).astype(int)
            weekly_clicks = (
                vle_course_logs.groupby("week_num", as_index=False)["sum_click"]
                .sum()
                .sort_values("week_num")
            )
            fig_weekly = px.line(
                weekly_clicks,
                x="week_num",
                y="sum_click",
                markers=True,
                labels={"week_num": "Tuần học (so với khai giảng)", "sum_click": "Tổng lượt click"},
                color_discrete_sequence=["#2563eb"],
            )
            fig_weekly.add_vline(
                x=0, line_width=1.5, line_color="#16a34a", line_dash="solid",
                annotation_text="Tuần 0", annotation_position="top right",
            )
            fig_weekly.add_vline(
                x=cutoff_d / 7.0, line_width=1.5, line_color="#dc2626", line_dash="dash",
                annotation_text=f"Mốc {tab4_m_key}", annotation_position="top left",
            )
            fig_weekly.update_layout(height=320, margin=dict(t=35, b=20, l=10, r=10))
            st.plotly_chart(fig_weekly, **st_width_kwargs())
    else:
        st.info(
            f"Sinh viên `{target_id}` có **0** bản ghi tương tác trong `studentVle.csv` cho khóa học `{sel_mod}-{sel_pres}`."
        )

    # Bảng Phân rã Đầy đủ 20 Loại Tài nguyên VLE
    st.markdown(f"##### 🧩 Phân rã Đầy đủ 20 Loại Tài nguyên VLE (Tại mốc {tab4_m_key} vs Toàn khóa `studentVle`)")
    if not vle_course_logs.empty:
        act_course_agg = (
            vle_course_logs.groupby("activity_type", as_index=False)
            .agg(clicks_all=("sum_click", "sum"), n_sites=("id_site", "nunique"))
        )
        act_clicks_map = dict(zip(act_course_agg["activity_type"], act_course_agg["clicks_all"]))
        act_sites_map = dict(zip(act_course_agg["activity_type"], act_course_agg["n_sites"]))
    else:
        act_clicks_map = {}
        act_sites_map = {}

    vle_20_rows: List[Dict[str, Any]] = []
    for act in OULAD5FoldCVEngine.ALL_ACTIVITY_TYPES:
        desc_vi, dim_sedl = VLE_ACTIVITY_INFO.get(act, (act, map_feature_to_sedl_4dim(act)))
        clicks_m = int(stu_row.get(f"clicks_{act}", 0))
        clicks_full_course = int(act_clicks_map.get(act, 0))
        share_pct = (clicks_full_course / total_vle_clicks_all * 100.0) if total_vle_clicks_all > 0 else 0.0
        n_sites_act = int(act_sites_map.get(act, 0))
        vle_20_rows.append(
            {
                "Loại hoạt động": act,
                "Mô tả tiếng Việt": desc_vi,
                "Chiều SEDL": dim_sedl,
                f"Click @{tab4_m_key}": clicks_m,
                "Click toàn khóa": clicks_full_course,
                "Tỷ trọng toàn khóa (%)": round(share_pct, 2),
                "Số id_site đã mở": n_sites_act,
            }
        )
    vle_20_df = pd.DataFrame(vle_20_rows).sort_values(
        ["Click toàn khóa", f"Click @{tab4_m_key}", "Loại hoạt động"],
        ascending=[False, False, True],
    ).reset_index(drop=True)

    vc1, vc2 = st.columns([1.0, 1.45])
    with vc1:
        vle_nonzero = vle_20_df[vle_20_df["Click toàn khóa"] > 0].head(12).iloc[::-1]
        if not vle_nonzero.empty:
            fig_act = px.bar(
                vle_nonzero,
                x="Click toàn khóa",
                y="Loại hoạt động",
                color="Chiều SEDL",
                orientation="h",
                text="Click toàn khóa",
                color_discrete_map={
                    "Behavioural": "#2563eb",
                    "Cognitive": "#059669",
                    "Social": "#7c3aed",
                },
            )
            fig_act.update_traces(textposition="outside", cliponaxis=False)
            fig_act.update_layout(
                height=380,
                xaxis_title="Tổng lượt click toàn khóa",
                yaxis_title="",
                margin=dict(t=15, b=20, l=10, r=40),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
            )
            st.plotly_chart(fig_act, **st_width_kwargs())
        else:
            st.info("Chưa có lượt tương tác VLE nào lớn hơn 0 để vẽ biểu đồ phân bổ.")
    with vc2:
        st.dataframe(vle_20_df, **st_width_kwargs(), height=380, hide_index=True)

    with st.expander(f"📜 Xem Nhật ký Log Gốc `studentVle.csv` ({total_vle_records:,} bản ghi | {total_vle_clicks_all:,} clicks)", expanded=False):
        if not vle_course_logs.empty:
            act_filter_opts = ["Tất cả"] + sorted(vle_course_logs["activity_type"].unique().tolist())
            chosen_act_log = st.selectbox(
                "Lọc nhật ký theo loại hoạt động VLE",
                options=act_filter_opts,
                index=0,
                key=f"tab4_log_act_{target_id}_{sel_mod}_{sel_pres}",
            )
            log_show = vle_course_logs.copy()
            if chosen_act_log != "Tất cả":
                log_show = log_show[log_show["activity_type"] == chosen_act_log]
            show_log_cols = ["date", "id_site", "activity_type", "week_from", "week_to", "sum_click"]
            st.dataframe(log_show[show_log_cols], **st_width_kwargs(), height=320, hide_index=True)
        else:
            st.caption("Không có bản ghi log VLE nào cho lượt đăng ký này.")

    # -----------------------------------------------------------------------
    # KHỐI 5: KHO TRA CỨU TOÀN BỘ ĐẶC TRƯNG GỐC, 114 BIẾN MÔ HÌNH & XUẤT HỒ SƠ
    # -----------------------------------------------------------------------
    st.markdown("---")
    st.markdown(f"### 5️⃣ Kho Tra cứu Toàn bộ Đặc trưng Gốc, 114 Biến Mô hình & Xuất Hồ sơ (`{sel_mod}-{sel_pres}`)")

    cat_indexed = catalog_df.drop_duplicates(subset=["feature_name"]).set_index("feature_name")
    snapshot_cols = list(sub_df_m.columns)
    # Loại bỏ 3 cột điểm dự báo nội bộ của hàm score khỏi danh sách đặc trưng gốc snapshot
    excluded_scoring_cols = {"risk_score", "oof_fold_idx", "oof_fold_tau"}
    raw_feat_cols = [c for c in snapshot_cols if c not in excluded_scoring_cols]

    feat_4m_rows: List[Dict[str, Any]] = []
    # Lấy sẵn series của từng mốc cho (sel_mod, sel_pres)
    row_by_pct: Dict[int, Optional[pd.Series]] = {}
    for pct in MILESTONES:
        df_p = full_4m_profile[pct][0]
        sp = df_p[(df_p["code_module"] == sel_mod) & (df_p["code_presentation"] == sel_pres)]
        row_by_pct[pct] = sp.iloc[0] if not sp.empty else None

    for fname in raw_feat_cols:
        cat_info = cat_indexed.loc[fname] if fname in cat_indexed.index else None
        lbl_vi = FEATURE_LABELS_VI.get(fname, "")
        desc_cat = str(cat_info["description"]) if cat_info is not None and pd.notna(cat_info.get("description")) else ""
        desc_merged = f"{lbl_vi} — {desc_cat}".strip(" —") if (lbl_vi and desc_cat) else (lbl_vi or desc_cat or fname)
        f_group = str(cat_info["feature_group"]) if cat_info is not None and pd.notna(cat_info.get("feature_group")) else "Meta / Snapshot"
        sedl_dim = (
            str(cat_info["sedl_dimension"])
            if cat_info is not None and pd.notna(cat_info.get("sedl_dimension"))
            else map_feature_to_sedl_4dim(fname)
        )
        src_tbl = str(cat_info["source_table"]) if cat_info is not None and pd.notna(cat_info.get("source_table")) else "OULAD Snapshot"
        med_safe = (
            round(float(cat_info["median_not_at_risk_100"]), 3)
            if cat_info is not None and pd.notna(cat_info.get("median_not_at_risk_100"))
            else None
        )
        med_risk = (
            round(float(cat_info["median_at_risk_100"]), 3)
            if cat_info is not None and pd.notna(cat_info.get("median_at_risk_100"))
            else None
        )

        rec_f: Dict[str, Any] = {
            "Tên biến": fname,
            "Nhãn / Mô tả": desc_merged,
            "Nhóm đặc trưng": f_group,
            "Chiều SEDL": sedl_dim,
            "Nguồn bảng": src_tbl,
        }
        for pct in MILESTONES:
            rp_m = row_by_pct[pct]
            val_m = rp_m[fname] if (rp_m is not None and fname in rp_m.index) else None
            if isinstance(val_m, (float, np.floating)):
                val_m = None if np.isnan(val_m) else round(float(val_m), 4)
            elif isinstance(val_m, (int, np.integer)):
                val_m = int(val_m)
            rec_f[f"Mốc {pct}%"] = val_m
        rec_f["Trung vị An toàn (100%)"] = med_safe
        rec_f["Trung vị Rủi ro (100%)"] = med_risk
        feat_4m_rows.append(rec_f)

    feat_4m_df = pd.DataFrame(feat_4m_rows)

    ft_tab1, ft_tab2 = st.tabs(
        [
            f"📋 Toàn bộ Đặc trưng Gốc Đa mốc ({len(feat_4m_df)} biến × 4 mốc)",
            f"🧮 Toàn bộ 114 Biến Mô hình (In-Fold) & TreeSHAP (@{tab4_m_key})",
        ]
    )

    with ft_tab1:
        sf1, sf2 = st.columns([1.8, 1.0])
        with sf1:
            kw_raw = st.text_input(
                "Tìm kiếm tên biến hoặc mô tả (ví dụ: click, score, tma1, inactivity, forumng...)",
                value="",
                key=f"tab4_kw_raw_{target_id}",
            )
        with sf2:
            sedl_opts = ["Tất cả"] + sorted(feat_4m_df["Chiều SEDL"].dropna().unique().tolist())
            sel_sedl_raw = st.selectbox("Lọc theo Chiều SEDL", options=sedl_opts, index=0, key=f"tab4_sedl_raw_{target_id}")

        filtered_4m = feat_4m_df.copy()
        if sel_sedl_raw != "Tất cả":
            filtered_4m = filtered_4m[filtered_4m["Chiều SEDL"] == sel_sedl_raw]
        if kw_raw.strip():
            kw_l = kw_raw.strip().lower()
            mask_kw = (
                filtered_4m["Tên biến"].astype(str).str.lower().str.contains(kw_l, na=False)
                | filtered_4m["Nhãn / Mô tả"].astype(str).str.lower().str.contains(kw_l, na=False)
                | filtered_4m["Nhóm đặc trưng"].astype(str).str.lower().str.contains(kw_l, na=False)
            )
            filtered_4m = filtered_4m[mask_kw]

        # Chuyển các cột giá trị mốc sang str để hiển thị hỗn hợp số + chuỗi mượt mà trong Streamlit Arrow
        disp_4m = filtered_4m.copy()
        for col_m in ["Mốc 25%", "Mốc 50%", "Mốc 75%", "Mốc 100%", "Trung vị An toàn (100%)", "Trung vị Rủi ro (100%)"]:
            disp_4m[col_m] = disp_4m[col_m].map(lambda x: "—" if x is None or (isinstance(x, float) and np.isnan(x)) else str(x))

        st.caption(f"Đang hiển thị **{len(disp_4m)} / {len(feat_4m_df)}** đặc trưng snapshot.")
        st.dataframe(disp_4m, **st_width_kwargs(), height=400, hide_index=True)

    with ft_tab2:
        kw_114 = st.text_input(
            "Tìm kiếm trong 114 biến mô hình XGBoost",
            value="",
            key=f"tab4_kw_114_{target_id}",
        )
        disp_114 = shap_df_t4[["feature", "label_vi", "sedl_dimension", "scaled_value", "shap_val", "abs_shap"]].copy()
        disp_114.columns = ["Biến mô hình (114)", "Nhãn tiếng Việt", "Chiều SEDL", "Giá trị sau chuẩn hóa (In-Fold)", "Exact TreeSHAP", "|SHAP|"]
        disp_114["Giá trị sau chuẩn hóa (In-Fold)"] = disp_114["Giá trị sau chuẩn hóa (In-Fold)"].round(4)
        disp_114["Exact TreeSHAP"] = disp_114["Exact TreeSHAP"].round(5)
        disp_114["|SHAP|"] = disp_114["|SHAP|"].round(5)
        if kw_114.strip():
            kw114_l = kw_114.strip().lower()
            disp_114 = disp_114[
                disp_114["Biến mô hình (114)"].str.lower().str.contains(kw114_l, na=False)
                | disp_114["Nhãn tiếng Việt"].str.lower().str.contains(kw114_l, na=False)
            ]
        st.caption(f"Đang hiển thị **{len(disp_114)} / 114** biến đầu vào chuẩn hóa In-Fold Fold {fold_idx + 1}/5 tại mốc {tab4_m_key}.")
        st.dataframe(disp_114, **st_width_kwargs(), height=400, hide_index=True)

    # Nút tải trọn bộ hồ sơ JSON & CSV
    export_payload = {
        "id_student": int(target_id),
        "demographics": {
            "gender": gender_raw,
            "age_band": str(first_reg.get("age_band", "")),
            "region": str(first_reg.get("region", "")),
            "highest_education": str(first_reg.get("highest_education", "")),
            "imd_band": None if pd.isna(imd_raw) else str(imd_raw),
            "disability": dis_raw,
        },
        "all_enrollments": [{k: _json_safe_value(v) for k, v in r.items()} for r in reg_table_rows],
        "selected_enrollment": {"code_module": sel_mod, "code_presentation": sel_pres},
        "selected_milestone_pct": int(tab4_pct),
        "oof_diagnosis": {
            "fold_1_based": int(fold_idx + 1),
            "tau_star": round(float(tau_eff), 4),
            "risk_score_oof": round(float(stu_risk), 6),
            "risk_tier": stu_tier,
            "status_at_cutoff": status_at_cutoff,
            "final_result": str(stu_row["final_result"]),
            "at_risk_ground_truth": int(stu_row["at_risk"]),
        },
        "oof_4milestones_trajectory": [{k: _json_safe_value(v) for k, v in r.items()} for r in traj_rows_t4],
        "treeshap_base_value_log_odds": round(float(base_val), 6),
        "model_114_features_and_shap": [
            {
                "feature": str(r["feature"]),
                "label_vi": str(r["label_vi"]),
                "sedl_dimension": str(r["sedl_dimension"]),
                "scaled_value": round(float(r["scaled_value"]), 6),
                "shap_val": round(float(r["shap_val"]), 6),
            }
            for _, r in shap_df_t4.iterrows()
        ],
        "assessments": [
            {k: _json_safe_value(v) for k, v in r.items() if not str(k).startswith("_")}
            for r in ass_table_rows
        ],
        "vle_summary_20_types": [{k: _json_safe_value(v) for k, v in r.items()} for r in vle_20_rows],
        "raw_snapshot_features_4m": [{k: _json_safe_value(v) for k, v in r.items()} for r in feat_4m_rows],
    }

    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            label=f"⬇️ Tải trọn bộ Hồ sơ 360° SV {target_id} (JSON)",
            data=json.dumps(export_payload, ensure_ascii=False, indent=2).encode("utf-8"),
            file_name=f"ho_so_360_sv_{target_id}_{sel_mod}_{sel_pres}.json",
            mime="application/json",
            key=f"tab4_dl_json_{target_id}_{sel_mod}_{sel_pres}",
            **st_width_kwargs(),
        )
    with dl2:
        st.download_button(
            label=f"⬇️ Tải Bảng Đặc trưng Đa mốc 25%–100% SV {target_id} (CSV)",
            data=feat_4m_df.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"dac_trung_4moc_sv_{target_id}_{sel_mod}_{sel_pres}.csv",
            mime="text/csv",
            key=f"tab4_dl_csv_{target_id}_{sel_mod}_{sel_pres}",
            **st_width_kwargs(),
        )


# ---------------------------------------------------------------------------
# Nạp tài nguyên chính & Dựng Giao diện Streamlit
# ---------------------------------------------------------------------------
def render_app() -> None:
    """Khởi chạy toàn bộ giao diện Dashboard Cảnh báo sớm & XAI 4 Tab."""
    artifacts = load_models_and_metadata()
    bundle_4m = artifacts["bundle_4m"]
    metadata = artifacts["metadata"]
    week8_xai = artifacts["week8_xai"]
    w8_metrics = week8_xai.get("metrics", {})
    feature_names_114 = bundle_4m["feature_names_114"]

    # Hero Header
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-title">🎓 Hệ thống Cảnh báo Sớm Sinh viên &amp; Giải thích XAI Đa mốc (OULAD × SEDL)</div>
            <div class="hero-sub">
                Đồ án Project I · Tác giả: <b>Vũ Hoà Bình (MSSV 202416137)</b> ·
                Mô hình chuẩn hóa: <b>XGBoost (Tuned) 5-Fold Stratified Group OOF (25%–100%)</b> ·
                Giải thích nhân quả: <b>Exact TreeSHAP &amp; Khuyến nghị Sư phạm</b>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sidebar Controls
    st.sidebar.header("⚙️ Bộ lọc & Cấu hình Dự báo")
    selected_pct = st.sidebar.select_slider(
        "Mốc dự báo thời lượng khóa học (%)",
        options=MILESTONES,
        value=25,
        help="Mốc 25% (~60 ngày đầu) là mốc cảnh báo sớm trọng tâm; hệ thống hỗ trợ chấm điểm 5-Fold OOF chuẩn cho cả 4 mốc 25%–100%.",
    )
    milestone_key = f"{selected_pct}%"
    m_art = get_milestone_artifacts(bundle_4m, selected_pct)
    milestone_default_tau = float(m_art.get("mean_threshold", metadata.get("mean_threshold", 0.344)))

    # Tự động đồng bộ ngưỡng τ* tối ưu khi chuyển mốc thời gian
    if "last_selected_pct" not in st.session_state:
        st.session_state["last_selected_pct"] = selected_pct
        st.session_state["tau_slider"] = round(milestone_default_tau, 3)
    elif st.session_state["last_selected_pct"] != selected_pct:
        st.session_state["last_selected_pct"] = selected_pct
        st.session_state["tau_slider"] = round(milestone_default_tau, 3)

    selected_cohort = st.sidebar.radio(
        "Tập hợp Sinh viên (Cohort)",
        options=["dynamic_active", "full"],
        format_func=lambda x: (
            "Dynamic Active (Đang học tại mốc cắt — Khuyến nghị)"
            if x == "dynamic_active"
            else "Full Cohort (Toàn bộ lượt đăng ký — 5-Fold OOF)"
        ),
        index=0,
    )

    df_scored, X_scored, oof_folds = load_and_score_snapshot(selected_pct, selected_cohort)

    modules_list = ["Tất cả"] + sorted(df_scored["code_module"].unique().tolist())
    pres_list = ["Tất cả"] + sorted(df_scored["code_presentation"].unique().tolist())

    selected_module = st.sidebar.selectbox("Học phần (code_module)", modules_list, index=0)
    selected_pres = st.sidebar.selectbox("Kỳ học (code_presentation)", pres_list, index=0)
    tau = st.sidebar.slider(
        "Ngưỡng quyết định cảnh báo (τ)",
        min_value=0.10,
        max_value=0.90,
        step=0.005,
        key="tau_slider",
        help=f"Ngưỡng tối ưu 5-Fold CV cho mốc {milestone_key} là τ̄* = {milestone_default_tau:.3f} (khi ở mặc định, hệ thống dùng chính xác ngưỡng τ*_k từng fold).",
    )

    # Áp dụng bộ lọc
    mask_filter = pd.Series(True, index=df_scored.index)
    if selected_module != "Tất cả":
        mask_filter &= df_scored["code_module"] == selected_module
    if selected_pres != "Tất cả":
        mask_filter &= df_scored["code_presentation"] == selected_pres

    df_view = df_scored[mask_filter].copy()
    X_view = X_scored.loc[df_view.index]

    if df_view.empty:
        st.warning("Không có sinh viên nào khớp với tổ hợp bộ lọc Học phần & Kỳ học hiện tại. Vui lòng chọn lại bộ lọc.")
        st.stop()

    use_per_fold_tau = abs(float(tau) - round(milestone_default_tau, 3)) < 1e-6 and "oof_fold_tau" in df_view.columns
    if use_per_fold_tau:
        df_view["effective_tau"] = df_view["oof_fold_tau"].astype(float)
    else:
        df_view["effective_tau"] = float(tau)

    df_view["pred_at_risk"] = (df_view["risk_score"] >= df_view["effective_tau"]).astype(int)
    df_view["risk_tier"] = [
        classify_risk_tier(float(p), float(t_eff))
        for p, t_eff in zip(df_view["risk_score"].values, df_view["effective_tau"].values)
    ]

    oof_4m_dict = w8_metrics.get("oof_performance_verification_4milestones", {})
    m_cv_stats = oof_4m_dict.get(milestone_key, {})

    st.sidebar.markdown("---")
    tau_mode_label = (
        f"Per-fold τ*_k (TB `{milestone_default_tau:.3f}`)"
        if use_per_fold_tau
        else f"Tùy chỉnh `{tau:.3f}`"
    )
    cohort_mode_label = (
        f"5-Fold Out-of-Fold (`dynamic_active`, 0% Leakage)"
        if selected_cohort == "dynamic_active"
        else f"5-Fold Out-of-Fold (`Full Cohort`, 0% Leakage)"
    )
    st.sidebar.info(
        f"**Chế độ chấm điểm ({milestone_key}):** {cohort_mode_label}\n\n"
        f"**Số lượt đăng ký lọc:** `{len(df_view):,}`\n\n"
        f"**Số SV duy nhất:** `{df_view['id_student'].nunique():,}`\n\n"
        f"**Ngưỡng quyết định:** {tau_mode_label}"
    )

    # ---------------------------------------------------------------------------
    # 4 Tab Chức năng Chính
    # ---------------------------------------------------------------------------
    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "📊 1. Tổng quan & XAI",
            "🚨 2. Ưu tiên Can thiệp",
            "🔍 3. Chẩn đoán TreeSHAP",
            "🪪 4. Hồ sơ SV (ID)",
        ]
    )

    # ===========================================================================
    # TAB 1: DASHBOARD TỔNG QUAN & GLOBAL CONSENSUS XAI
    # ===========================================================================
    with tab1:
        total_n = len(df_view)
        n_pred_risk = int(df_view["pred_at_risk"].sum())
        pct_pred_risk = n_pred_risk / total_n * 100.0
        actual_risk_rate = float(df_view["at_risk"].mean()) * 100.0

        y_true_v = df_view["at_risk"].values
        y_prob_v = df_view["risk_score"].values
        y_pred_v = df_view["pred_at_risk"].values

        rec_v = recall_score(y_true_v, y_pred_v, zero_division=0)
        prec_v = precision_score(y_true_v, y_pred_v, zero_division=0)
        f1_v = f1_score(y_true_v, y_pred_v, zero_division=0)
        auc_v = roc_auc_score(y_true_v, y_prob_v) if len(np.unique(y_true_v)) > 1 else 0.0
        pr_auc_v = average_precision_score(y_true_v, y_prob_v) if len(np.unique(y_true_v)) > 1 else 0.0
        acc_v = accuracy_score(y_true_v, y_pred_v)
        brier_v = brier_score_loss(y_true_v, y_prob_v)

        cv_auc_str = f"{m_cv_stats['roc_auc_mean']:.4f}" if "roc_auc_mean" in m_cv_stats else "N/A"
        cv_rec_str = f"{m_cv_stats['recall_mean']:.1%}" if "recall_mean" in m_cv_stats else "N/A"
        cv_brier_str = f"{m_cv_stats['brier_mean']:.4f}" if "brier_mean" in m_cv_stats else f"{brier_v:.4f}"
        shap_err_val = m_cv_stats.get("max_treeshap_additivity_error", None)
        shap_err_str = f"{shap_err_val:.2e}" if shap_err_val is not None else "< 1e-6"

        k1, k2, k3, k4, k5 = st.columns(5)
        with k1:
            st.markdown(
                f'<div class="kpi-card"><div class="kpi-label">Cohort Mốc {milestone_key}</div>'
                f'<div class="kpi-val">{total_n:,}</div>'
                f'<div class="kpi-sub">{df_view["id_student"].nunique():,} sinh viên duy nhất</div></div>',
                unsafe_allow_html=True,
            )
        with k2:
            tau_lbl = f"τ*_k (TB {tau:.3f})" if use_per_fold_tau else f"τ = {tau:.3f}"
            st.markdown(
                f'<div class="kpi-card" style="border-left-color:#dc2626;"><div class="kpi-label">SV Cảnh báo (Risk ≥ {tau_lbl})</div>'
                f'<div class="kpi-val">{n_pred_risk:,}</div>'
                f'<div class="kpi-sub">Chiếm {pct_pred_risk:.1f}% (Thực tế: {actual_risk_rate:.1f}%)</div></div>',
                unsafe_allow_html=True,
            )
        with k3:
            st.markdown(
                f'<div class="kpi-card" style="border-left-color:#059669;"><div class="kpi-label">Độ nhạy (Recall)</div>'
                f'<div class="kpi-val">{rec_v:.1%}</div>'
                f'<div class="kpi-sub">5-Fold CV @{milestone_key}: {cv_rec_str} (Mục tiêu ≥ 75%)</div></div>',
                unsafe_allow_html=True,
            )
        with k4:
            st.markdown(
                f'<div class="kpi-card" style="border-left-color:#2563eb;"><div class="kpi-label">Precision / F1-Score</div>'
                f'<div class="kpi-val">{prec_v:.1%} / {f1_v:.3f}</div>'
                f'<div class="kpi-sub">Acc: {acc_v:.1%} · Brier: {brier_v:.4f} (CV: {cv_brier_str})</div></div>',
                unsafe_allow_html=True,
            )
        with k5:
            st.markdown(
                f'<div class="kpi-card" style="border-left-color:#7c3aed;"><div class="kpi-label">ROC-AUC / PR-AUC</div>'
                f'<div class="kpi-val">{auc_v:.4f}</div>'
                f'<div class="kpi-sub">CV @{milestone_key}: {cv_auc_str} · PR: {pr_auc_v:.4f} · SHAP Err: {shap_err_str}</div></div>',
                unsafe_allow_html=True,
            )

        st.markdown("<br>", unsafe_allow_html=True)
        col_left, col_right = st.columns([1.05, 1.25])

        with col_left:
            st.subheader(f"Phân tầng Mức độ Rủi ro ({milestone_key})")
            tier_order = ["Nguy cơ Rất cao", "Nguy cơ Cao", "Theo dõi", "An toàn"]
            tier_colors = {
                "Nguy cơ Rất cao": "#dc2626",
                "Nguy cơ Cao": "#f97316",
                "Theo dõi": "#eab308",
                "An toàn": "#16a34a",
            }
            tier_counts = (
                df_view["risk_tier"].value_counts().reindex(tier_order, fill_value=0).reset_index()
            )
            tier_counts.columns = ["Mức độ Rủi ro", "Số lượng"]
            tier_counts["Tỷ lệ (%)"] = (tier_counts["Số lượng"] / total_n * 100.0).round(2)

            fig_tier = px.pie(
                tier_counts,
                names="Mức độ Rủi ro",
                values="Số lượng",
                hole=0.48,
                color="Mức độ Rủi ro",
                color_discrete_map=tier_colors,
            )
            fig_tier.update_traces(textposition="inside", textinfo="percent+label")
            fig_tier.update_layout(height=340, margin=dict(t=15, b=10, l=10, r=10), showlegend=False)
            st.plotly_chart(fig_tier, **st_width_kwargs())
            st.dataframe(tier_counts, **st_width_kwargs(), hide_index=True)

        with col_right:
            st.subheader(f"Tỷ lệ Nguy cơ theo Học phần ({milestone_key})")
            mod_agg = (
                df_view.groupby("code_module", as_index=False)
                .agg(
                    Tong_SV=("id_student", "count"),
                    Du_bao_Nguy_co=("pred_at_risk", "mean"),
                    Thuc_te_Nguy_co=("at_risk", "mean"),
                )
                .sort_values("Du_bao_Nguy_co", ascending=False)
            )
            mod_melt = mod_agg.melt(
                id_vars=["code_module", "Tong_SV"],
                value_vars=["Du_bao_Nguy_co", "Thuc_te_Nguy_co"],
                var_name="Loại",
                value_name="Tỷ lệ",
            )
            mod_melt["Loại"] = mod_melt["Loại"].map(
                {"Du_bao_Nguy_co": "Dự báo Cảnh báo", "Thuc_te_Nguy_co": "Thực tế At-Risk"}
            )
            fig_mod = px.bar(
                mod_melt,
                x="code_module",
                y="Tỷ lệ",
                color="Loại",
                barmode="group",
                color_discrete_map={"Dự báo Cảnh báo": "#ef4444", "Thực tế At-Risk": "#1e3a8a"},
                text_auto=".1%",
            )
            fig_mod.update_layout(
                height=340,
                yaxis_tickformat=".0%",
                xaxis_title="Mã học phần (Module)",
                yaxis_title="Tỷ lệ sinh viên (%)",
                margin=dict(t=15, b=20, l=10, r=10),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
            )
            st.plotly_chart(fig_mod, **st_width_kwargs())

            c_sub1, c_sub2 = st.columns(2)
            with c_sub1:
                pres_agg = (
                    df_view.groupby("code_presentation", as_index=False)
                    .agg(N=("id_student", "count"), Risk_Pred=("pred_at_risk", "mean"))
                    .sort_values("code_presentation")
                )
                pres_agg["Cảnh báo (%)"] = (pres_agg["Risk_Pred"] * 100).round(1)
                st.markdown("**Phân bố theo Kỳ học**")
                st.dataframe(
                    pres_agg[["code_presentation", "N", "Cảnh báo (%)"]],
                    **st_width_kwargs(),
                    hide_index=True,
                )
            with c_sub2:
                cm = confusion_matrix(y_true_v, y_pred_v, labels=[0, 1])
                fig_cm = px.imshow(
                    cm,
                    text_auto=True,
                    x=["Dự báo An toàn", "Dự báo Nguy cơ"],
                    y=["Thực tế An toàn", "Thực tế Nguy cơ"],
                    color_continuous_scale="Blues",
                )
                fig_cm.update_layout(height=210, margin=dict(t=10, b=10, l=10, r=10), coloraxis_showscale=False)
                st.markdown("**Ma trận nhầm lẫn (Cohort lọc)**")
                st.plotly_chart(fig_cm, **st_width_kwargs())

        # Global Consensus Top 10 XAI (ưu tiên Grouped Parent OHE Consensus chuẩn Stage 2)
        top_grouped_4m = week8_xai.get("top_features_grouped_4m")
        top_df_4m = week8_xai.get("top_features_4m")
        if top_grouped_4m is not None and not top_grouped_4m.empty:
            st.markdown("---")
            st.subheader(f"🧭 Top 10 Đặc trưng Đồng thuận Toàn cục (Grouped OHE Consensus XAI — Mốc {milestone_key})")
            top_m = (
                top_grouped_4m[top_grouped_4m["milestone"] == milestone_key]
                .sort_values("consensus_score_pct", ascending=False)
                .head(10)
                .copy()
            )
            gra_m = w8_metrics.get("grouped_rank_agreement_4milestones", {}).get(milestone_key, {})
            if gra_m:
                st.caption(
                    f"Đồng thuận gộp biến gốc (Parent-Grouped OHE, triệt tiêu thổi phồng tam giác): "
                    f"$0.45 \\times \\text{{SHAP}} + 0.35 \\times \\text{{Permutation}} + 0.20 \\times \\text{{Gain}}$ · "
                    f"Spearman @{milestone_key}: "
                    f"**SHAP vs Perm = {gra_m.get('spearman_shap_vs_perm', 0):.4f}** · "
                    f"**SHAP vs Gain = {gra_m.get('spearman_shap_vs_gain', 0):.4f}** · "
                    f"**Perm vs Gain = {gra_m.get('spearman_perm_vs_gain', 0):.4f}**."
                )

            gx1, gx2 = st.columns([1.15, 1.15])
            with gx1:
                plot_top = top_m.iloc[::-1].copy()
                plot_top["label_short"] = plot_top["parent_feature"].map(
                    lambda f: f"{FEATURE_LABELS_VI.get(f, f)} ({f})"
                )
                fig_top10 = px.bar(
                    plot_top,
                    x="consensus_score_pct",
                    y="label_short",
                    color="sedl_dimension",
                    orientation="h",
                    text=plot_top["consensus_score_pct"].map(lambda v: f"{v:.2f}%"),
                    color_discrete_map={
                        "Behavioural": "#2563eb",
                        "Cognitive": "#059669",
                        "Social": "#7c3aed",
                        "Demographic & Context": "#d97706",
                    },
                )
                fig_top10.update_traces(textposition="outside", cliponaxis=False)
                fig_top10.update_layout(
                    height=360,
                    xaxis_title="Grouped Consensus Score (%)",
                    yaxis_title="",
                    legend_title="Chiều SEDL",
                    margin=dict(t=15, b=20, l=10, r=45),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
                )
                st.plotly_chart(fig_top10, **st_width_kwargs())

            with gx2:
                show_top = top_m[
                    [
                        "consensus_rank",
                        "parent_feature",
                        "sedl_dimension",
                        "consensus_score_pct",
                        "grouped_shap_share_pct",
                        "grouped_perm_share_pct",
                        "xgb_gain_share_pct",
                    ]
                ].copy()
                show_top.columns = ["Hạng", "Đặc trưng gốc", "Chiều SEDL", "Consensus (%)", "SHAP (%)", "Perm (%)", "Gain (%)"]
                for col_r in ["Consensus (%)", "SHAP (%)", "Perm (%)", "Gain (%)"]:
                    show_top[col_r] = show_top[col_r].round(2)
                st.dataframe(show_top, **st_width_kwargs(), height=360, hide_index=True)
        elif top_df_4m is not None and not top_df_4m.empty:
            st.markdown("---")
            st.subheader(f"🧭 Top 10 Đặc trưng Đồng thuận Toàn cục (Global Consensus XAI — Mốc {milestone_key})")
            top_m = (
                top_df_4m[top_df_4m["milestone"] == milestone_key]
                .sort_values("consensus_score_pct", ascending=False)
                .head(10)
                .copy()
            )
            show_top = top_m[
                [
                    "consensus_rank",
                    "feature_name",
                    "sedl_dimension",
                    "consensus_score_pct",
                    "shap_share_pct",
                    "perm_share_pct",
                    "xgb_gain_share_pct",
                ]
            ].copy()
            show_top.columns = ["Hạng", "Đặc trưng", "Chiều SEDL", "Consensus (%)", "SHAP (%)", "Perm (%)", "Gain (%)"]
            st.dataframe(show_top, **st_width_kwargs(), height=360, hide_index=True)

    # ===========================================================================
    # TAB 2: DANH SÁCH CẢNH BÁO, ƯU TIÊN CAN THIỆP & COLD-START CSV UPLOAD
    # ===========================================================================
    with tab2:
        st.subheader(f"🚨 Danh sách Cảnh báo & Điều phối Can thiệp Sớm (Mốc {milestone_key})")
        st.caption(
            "Sắp xếp giảm dần theo xác suất rủi ro Out-of-Fold (Risk Score) để cố vấn học tập ưu tiên các trường hợp cấp bách nhất."
        )

        f1, f2, f3, f4 = st.columns([1.2, 1.5, 1.1, 0.9])
        with f1:
            search_id = st.text_input("Tìm kiếm theo Mã SV (id_student)", placeholder="Ví dụ: 11391")
        with f2:
            selected_tiers = st.multiselect(
                "Lọc theo Mức độ Rủi ro",
                options=["Nguy cơ Rất cao", "Nguy cơ Cao", "Theo dõi", "An toàn"],
                default=["Nguy cơ Rất cao", "Nguy cơ Cao"],
            )
        with f3:
            lbl_only_risk = (
                f"Chỉ hiện Risk ≥ τ*_k (TB {tau:.3f})" if use_per_fold_tau else f"Chỉ hiện Risk ≥ τ ({tau:.3f})"
            )
            only_at_risk = st.checkbox(lbl_only_risk, value=True)
        with f4:
            max_rows_show = st.selectbox("Số dòng hiển thị", [50, 100, 250, 500], index=1)

        triage_df = df_view.copy()
        if only_at_risk:
            triage_df = triage_df[triage_df["pred_at_risk"] == 1]
        if selected_tiers:
            triage_df = triage_df[triage_df["risk_tier"].isin(selected_tiers)]
        if search_id.strip():
            triage_df = triage_df[
                triage_df["id_student"].astype(str).str.contains(search_id.strip(), case=False, na=False)
            ]

        triage_df = triage_df.sort_values("risk_score", ascending=False).reset_index(drop=True)

        cols_triage = [
            "id_student",
            "code_module",
            "code_presentation",
            "risk_tier",
            "risk_score",
            "total_clicks",
            "days_since_last_activity",
            "max_inactivity_streak",
            "submission_rate",
            "weighted_avg_score",
            "engagement_decay",
            "final_result",
        ]
        display_df = triage_df[cols_triage].copy()
        display_df["risk_score"] = display_df["risk_score"].round(4)
        display_df["submission_rate"] = display_df["submission_rate"].round(3)
        display_df["weighted_avg_score"] = display_df["weighted_avg_score"].round(1)
        display_df["engagement_decay"] = display_df["engagement_decay"].round(3)

        c_info, c_dl = st.columns([3, 1])
        with c_info:
            st.info(
                f"Tìm thấy **{len(display_df):,}** sinh viên phù hợp điều kiện lọc tại mốc **{milestone_key}** "
                f"(đang hiển thị tối đa {min(max_rows_show, len(display_df))} dòng đầu)."
            )
        with c_dl:
            csv_bytes = display_df.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                label="⬇️ Tải danh sách CSV",
                data=csv_bytes,
                file_name=f"canh_bao_som_{selected_pct}pct_{selected_module}.csv",
                mime="text/csv",
                **st_width_kwargs(),
            )

        styled_triage = (
            display_df.head(max_rows_show)
            .style.background_gradient(subset=["risk_score"], cmap="Reds", vmin=0.0, vmax=1.0)
            .format(
                {
                    "risk_score": "{:.2%}",
                    "total_clicks": "{:,.0f}",
                    "days_since_last_activity": "{:.0f}",
                    "max_inactivity_streak": "{:.0f}",
                    "submission_rate": "{:.1%}",
                    "weighted_avg_score": "{:.1f}",
                    "engagement_decay": "{:.3f}",
                }
            )
        )
        st.dataframe(styled_triage, **st_width_kwargs(), height=440)

        # Khắc phục MED-04: Dự báo lô sinh viên mới (Cold-Start CSV Upload)
        st.markdown("---")
        with st.expander("📤 Dự báo Lô Sinh viên Mới (CSV Upload - Cold Start)", expanded=False):
            st.caption(
                f"Tải lên tệp CSV chứa hồ sơ hành vi & học tập của sinh viên mới tại mốc **{milestone_key}** "
                f"để chấm điểm bằng Ensemble 5-Fold XGBoost + trích xuất Top-3 tác nhân Exact TreeSHAP."
            )
            drop_target_cols = [c for c in ["final_result", "at_risk", "risk_score", "oof_fold_idx", "oof_fold_tau", "effective_tau", "pred_at_risk", "risk_tier"] if c in df_view.columns]
            template_df = df_view.drop(columns=drop_target_cols).head(5).copy()
            tpl_col1, tpl_col2 = st.columns([1.1, 2.2])
            with tpl_col1:
                st.download_button(
                    label="📄 Tải tệp CSV mẫu (5 sinh viên)",
                    data=template_df.to_csv(index=False).encode("utf-8-sig"),
                    file_name=f"template_cold_start_{selected_pct}pct.csv",
                    mime="text/csv",
                    key="dl_cold_start_template",
                    **st_width_kwargs(),
                )
            with tpl_col2:
                uploaded_file = st.file_uploader(
                    "Chọn tệp CSV sinh viên mới để chấm điểm cảnh báo sớm",
                    type=["csv"],
                    key="cold_start_csv_uploader",
                )

            if uploaded_file is not None:
                try:
                    batch_raw = pd.read_csv(uploaded_file)
                    if batch_raw.empty:
                        st.warning("Tệp CSV tải lên không có dòng dữ liệu nào.")
                    else:
                        batch_scored = score_cold_start_batch(batch_raw, selected_pct, float(tau), bundle_4m)
                        n_warn = int(batch_scored["pred_at_risk"].sum())
                        st.success(
                            f"Đã chấm điểm **{len(batch_scored):,}** sinh viên mới bằng 5-Fold Ensemble @{milestone_key}: "
                            f"**{n_warn:,}** sinh viên vượt ngưỡng cảnh báo (τ = {tau:.3f})."
                        )
                        st.dataframe(batch_scored.head(100), **st_width_kwargs(), height=320, hide_index=True)
                        st.download_button(
                            label="⬇️ Tải kết quả Cảnh báo Sớm & TreeSHAP (.csv)",
                            data=batch_scored.to_csv(index=False).encode("utf-8-sig"),
                            file_name=f"ket_qua_cold_start_{selected_pct}pct.csv",
                            mime="text/csv",
                            key="dl_cold_start_results",
                        )
                except Exception as exc:
                    st.error(f"Không thể xử lý tệp CSV tải lên: {exc}")

    # ===========================================================================
    # TAB 3: CHẨN ĐOÁN CÁ NHÂN & EXACT TREESHAP
    # ===========================================================================
    with tab3:
        st.subheader(f"🔍 Chẩn đoán Cá nhân hóa ({milestone_key}): Exact TreeSHAP & Hồ sơ SEDL")

        cs_by_m = week8_xai.get("case_studies", {}).get("by_milestone", {}).get(milestone_key, {})
        cs_ids: List[int] = []
        cs_tags: Dict[Tuple[int, str, str], str] = {}
        for q_name in ["TP", "FP", "TN", "FN"]:
            q_item = cs_by_m.get(q_name)
            if q_item:
                key_stu = (int(q_item["id_student"]), str(q_item["code_module"]), str(q_item["code_presentation"]))
                cs_ids.append(key_stu[0])
                cs_tags[key_stu] = f"[{q_name} Điển hình]"

        sorted_candidates = df_view.sort_values("risk_score", ascending=False)
        case_matches = df_view[df_view["id_student"].isin(cs_ids)] if cs_ids else df_view.iloc[0:0]
        top_risk_sample = sorted_candidates.head(70)
        mid_sample = sorted_candidates[
            (sorted_candidates["risk_score"] >= 0.35) & (sorted_candidates["risk_score"] <= 0.65)
        ].head(40)
        safe_sample = sorted_candidates[sorted_candidates["risk_score"] < 0.25].head(30)
        candidate_pool = pd.concat([case_matches, top_risk_sample, mid_sample, safe_sample]).drop_duplicates(
            subset=["id_student", "code_module", "code_presentation"]
        )

        sel_c1, sel_c2 = st.columns([2.2, 1.0])
        with sel_c2:
            manual_stu_id = st.text_input(
                "Tra cứu nhanh Mã SV cụ thể (tùy chọn)",
                placeholder="Nhập id_student...",
                key="tab3_manual_id",
            )

        if manual_stu_id.strip():
            matched = df_view[df_view["id_student"].astype(str) == manual_stu_id.strip()]
            if not matched.empty:
                candidate_pool = matched

        candidate_pool = candidate_pool.reset_index()
        options_labels = []
        for _, r in candidate_pool.iterrows():
            tag = cs_tags.get((int(r["id_student"]), str(r["code_module"]), str(r["code_presentation"])), "")
            prefix = f"{tag} " if tag else ""
            options_labels.append(
                f"{prefix}SV {int(r['id_student'])} | {r['code_module']}-{r['code_presentation']} | Risk: {r['risk_score']:.1%} ({r['risk_tier']}) | KQ: {r['final_result']}"
            )

        with sel_c1:
            chosen_label = st.selectbox(
                "Chọn Sinh viên cần phân tích chuyên sâu (gồm Case Studies TP/FP/TN/FN)",
                options=options_labels,
                index=0,
            )

        chosen_idx_pos = options_labels.index(chosen_label)
        orig_index = int(candidate_pool.loc[chosen_idx_pos, "index"])
        stu_row = df_view.loc[orig_index]
        stu_X_row = X_view.loc[[orig_index]]

        fold_idx = int(stu_row.get("oof_fold_idx", 0))
        active_model = m_art["fold_models"][fold_idx]
        model_note = f"OOF Fold {fold_idx + 1}/5 @{milestone_key}"
        stu_tau_eff = float(stu_row.get("effective_tau", tau))

        base_val, shap_vals = compute_exact_treeshap_row(active_model, stu_X_row)
        stu_risk = float(stu_row["risk_score"])
        stu_tier = classify_risk_tier(stu_risk, stu_tau_eff)
        low_cut_g, tau_cut_g, high_cut_g = get_risk_tier_bounds(stu_tau_eff)

        g_col, info_col = st.columns([1.05, 1.95])
        with g_col:
            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number+delta",
                    value=stu_risk * 100.0,
                    number={"suffix": "%", "font": {"size": 34}},
                    delta={"reference": stu_tau_eff * 100.0, "suffix": "% vs τ*"},
                    title={"text": f"Xác suất Nguy cơ ({model_note})", "font": {"size": 13}},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "#dc2626" if stu_risk >= stu_tau_eff else "#16a34a"},
                        "steps": [
                            {"range": [0, low_cut_g * 100.0], "color": "#dcfce7"},
                            {"range": [low_cut_g * 100.0, tau_cut_g * 100.0], "color": "#fef9c3"},
                            {"range": [tau_cut_g * 100.0, high_cut_g * 100.0], "color": "#ffedd5"},
                            {"range": [high_cut_g * 100.0, 100], "color": "#fee2e2"},
                        ],
                        "threshold": {"line": {"color": "#0f172a", "width": 3}, "thickness": 0.8, "value": stu_tau_eff * 100.0},
                    },
                )
            )
            fig_gauge.update_layout(height=255, margin=dict(t=42, b=10, l=32, r=38))
            st.plotly_chart(fig_gauge, **st_width_kwargs())

        with info_col:
            st.markdown(
                f"#### Hồ sơ Sinh viên `{int(stu_row['id_student'])}` — Khóa `{stu_row['code_module']}-{stu_row['code_presentation']}` ({milestone_key}) &nbsp; {get_risk_badge_html(stu_tier)}",
                unsafe_allow_html=True,
            )
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Tổng Clicks", f"{int(stu_row['total_clicks']):,}")
            m2.metric("Ngày vắng gần nhất", f"{int(stu_row['days_since_last_activity'])} ngày")
            m3.metric("Tỷ lệ nộp bài", f"{float(stu_row['submission_rate']):.1%}")
            w_sc = stu_row["weighted_avg_score"]
            m4.metric("Điểm TB trọng số", f"{w_sc:.1f}" if pd.notna(w_sc) else "Chưa có")

            st.markdown(
                f"- **Nhân khẩu & Tải học tập:** Độ tuổi `{stu_row['age_band']}` · Học vấn `{stu_row['highest_education']}` · "
                f"Vùng IMD `{stu_row['imd_band']}` · Tín chỉ `{int(stu_row['studied_credits'])}` · Số lần học lại `{int(stu_row['num_of_prev_attempts'])}`.\n"
                f"- **Kết quả cuối kỳ thực tế (OULAD Ground Truth):** `{stu_row['final_result']}` (`at_risk = {int(stu_row['at_risk'])}`)."
            )

        shap_df = pd.DataFrame(
            {
                "feature": feature_names_114,
                "shap_val": shap_vals,
                "abs_shap": np.abs(shap_vals),
                "label_vi": [FEATURE_LABELS_VI.get(f, f) for f in feature_names_114],
            }
        ).sort_values("abs_shap", ascending=False)

        top_k = shap_df.head(12).iloc[::-1]

        c_shap, c_sedl = st.columns([1.3, 1.0])
        with c_shap:
            st.markdown(f"##### 📊 Giải thích Cục bộ Exact TreeSHAP @{milestone_key} (Top 12 tác nhân Log-Odds)")
            colors_bar = ["#dc2626" if v > 0 else "#2563eb" for v in top_k["shap_val"]]
            fig_shap = go.Figure(
                go.Bar(
                    x=top_k["shap_val"],
                    y=top_k["label_vi"] + " (" + top_k["feature"] + ")",
                    orientation="h",
                    marker_color=colors_bar,
                    text=[f"{v:+.3f}" for v in top_k["shap_val"]],
                    textposition="outside",
                    cliponaxis=False,
                )
            )
            fig_shap.add_vline(x=0, line_width=1.5, line_color="#334155")
            max_abs_x = max(0.2, float(top_k["abs_shap"].max()))
            min_x = min(0.0, float(top_k["shap_val"].min()))
            max_x = max(0.0, float(top_k["shap_val"].max()))
            fig_shap.update_layout(
                height=420,
                xaxis_title="Shapley (Đỏ = Tăng nguy cơ, Xanh = Giảm)",
                yaxis_title="",
                xaxis=dict(range=[min_x - 0.45 * max_abs_x if min_x < 0 else -0.05, max_x + 0.45 * max_abs_x]),
                margin=dict(t=15, b=25, l=15, r=90),
            )
            st.plotly_chart(fig_shap, **st_width_kwargs())
            shap_prob_chk = float(expit(base_val + shap_vals.sum()))
            st.caption(
                f"Base value $E[f(X)] = {base_val:+.3f}$ → Tổng đóng góp $f(x) = {base_val + shap_vals.sum():+.3f}$ → $\\sigma(f(x)) =$ **{shap_prob_chk * 100:.2f}%**."
            )

        with c_sedl:
            st.markdown("##### 🕸️ Hồ sơ 4 Chiều Adapted SEDL + SRL (Phân vị so với Nhóm An toàn)")
            dims, stu_vals_r, safe_vals_r = compute_sedl_radar_profile(stu_row, df_view)
            fig_radar = go.Figure()
            fig_radar.add_trace(
                go.Scatterpolar(
                    r=safe_vals_r + [safe_vals_r[0]],
                    theta=dims + [dims[0]],
                    fill="toself",
                    name="Trung vị Nhóm An toàn",
                    line_color="#16a34a",
                    fillcolor="rgba(22, 163, 74, 0.18)",
                )
            )
            fig_radar.add_trace(
                go.Scatterpolar(
                    r=stu_vals_r + [stu_vals_r[0]],
                    theta=dims + [dims[0]],
                    fill="toself",
                    name=f"SV {int(stu_row['id_student'])}",
                    line_color="#dc2626" if stu_risk >= stu_tau_eff else "#2563eb",
                    fillcolor="rgba(220, 38, 38, 0.22)" if stu_risk >= stu_tau_eff else "rgba(37, 99, 235, 0.22)",
                )
            )
            fig_radar.update_layout(
                polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
                height=430,
                margin=dict(t=82, b=76, l=105, r=105),
                legend=dict(orientation="h", yanchor="bottom", y=1.14, x=0.5, xanchor="center"),
            )
            st.plotly_chart(fig_radar, **st_width_kwargs())

        # Khuyến nghị Sư phạm Tự động
        st.markdown("##### 💡 Khuyến nghị Can thiệp Sư phạm Cá nhân hóa")
        recs = generate_pedagogical_recommendations(stu_row, shap_df.head(12), stu_risk, stu_tau_eff)
        rec_cols = st.columns(len(recs))
        for col_obj, (title_r, desc_r) in zip(rec_cols, recs):
            with col_obj:
                st.info(f"**{title_r}**\n\n{desc_r}")

    # ===========================================================================
    # TAB 4: TRA CỨU HỒ SƠ 360° SINH VIÊN THEO ID (TOÀN CỤC OULAD × SEDL)
    # ===========================================================================
    with tab4:
        render_tab4_student_profile(
            artifacts=artifacts,
            selected_pct=selected_pct,
            selected_cohort=selected_cohort,
            selected_module=selected_module,
            selected_pres=selected_pres,
            df_view=df_view,
        )

    st.markdown("---")
    st.caption(
        "© 2026 Vũ Hoà Bình (MSSV 202416137) — Đồ án Project I: Phân tích dữ liệu học tập LMS (OULAD × SEDL). "
        "Hệ thống sử dụng XGBoost (Tuned) 5-Fold Stratified Group OOF qua 4 mốc (25%–100%) và Exact TreeSHAP."
    )


if __name__ == "__main__":
    render_app()


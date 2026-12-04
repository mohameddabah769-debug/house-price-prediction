"""هندسة الخصائص (Feature Engineering) — مشتركة بين الـ Notebook وتطبيق Streamlit.

الفكرة: من 8 أعمدة خام نطلع خصائص أوضح للنموذج (نسبة الغرف للفرد، نسبة غرف النوم،
حجم الحي، والقرب من المدن الكبرى) بدل ما النموذج يستنتجها لوحده.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# إحداثيات تقريبية لأكبر مدن كاليفورنيا (خط العرض، خط الطول)
CITIES: dict[str, tuple[float, float]] = {
    "Los_Angeles": (34.0522, -118.2437),
    "San_Francisco": (37.7749, -122.4194),
    "San_Diego": (32.7157, -117.1611),
    "Sacramento": (38.5816, -121.4944),
    "Fresno": (36.7378, -119.7871),
}

RAW_COLS = [
    "MedInc", "HouseAge", "AveRooms", "AveBedrms",
    "Population", "AveOccup", "Latitude", "Longitude",
]

OUTLIER_COLS = ["AveRooms", "AveBedrms", "AveOccup", "Population"]


def haversine_km(lat1, lon1, lat2, lon2):
    """المسافة بالكيلومتر بين نقطتين على سطح الأرض."""
    r = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def add_features(frame: pd.DataFrame) -> pd.DataFrame:
    """يرجع نسخة جديدة من البيانات مع الخصائص المحسوبة (بدون تعديل الأصل)."""
    out = frame.copy()

    # متوسط عدد الغرف للفرد داخل المنزل
    out["RoomsPerPerson"] = out["AveRooms"] / out["AveOccup"].replace(0, np.nan)
    # نسبة غرف النوم من إجمالي الغرف (مؤشر على نوع الوحدة)
    out["BedroomRatio"] = out["AveBedrms"] / out["AveRooms"].replace(0, np.nan)
    # تقدير عدد الأسر في البلوك (السكان ÷ متوسط أفراد الأسرة)
    out["Households"] = out["Population"] / out["AveOccup"].replace(0, np.nan)

    # المسافة لأقرب مدينة كبرى
    dists = pd.DataFrame(
        {
            name: haversine_km(out["Latitude"], out["Longitude"], lat, lon)
            for name, (lat, lon) in CITIES.items()
        },
        index=out.index,
    )
    out["MinCityDist_km"] = dists.min(axis=1)

    return out


def cap_outliers(frame: pd.DataFrame, caps: dict[str, tuple[float, float]]) -> pd.DataFrame:
    """قص القيم الشاذة على حدود محسوبة من بيانات التدريب فقط (منع تسريب البيانات)."""
    out = frame.copy()
    for col, (lo, hi) in caps.items():
        if col in out.columns:
            out[col] = out[col].clip(lo, hi)
    return out


def build_input_frame(payload: dict) -> pd.DataFrame:
    """يبني سطر بيانات واحد من مدخلات المستخدم في التطبيق."""
    row = pd.DataFrame([{c: float(payload[c]) for c in RAW_COLS}])
    return row

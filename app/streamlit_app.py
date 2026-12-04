"""
تطبيق Streamlit — توقع أسعار العقارات في كاليفورنيا
مشروع 3 (Machine Learning) — بيستخدم الموديلات المحفوظة في models/ من الـ Notebook.
تشغيل:  streamlit run app/streamlit_app.py
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features import add_features, cap_outliers, RAW_COLS  # noqa: E402

MODEL_DIR = ROOT / "models"
FIG_DIR = ROOT / "reports" / "figures"
DATA_PATH = ROOT / "data" / "california_housing.csv"

st.set_page_config(page_title="توقع أسعار العقارات | California Housing",
                   page_icon="🏠", layout="wide")

st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem;}
      html, body, [class*="css"] { text-align: right; }
      div[data-testid="stMetricValue"] { direction: ltr; text-align: right; }
      .stTabs [data-baseweb="tab"] { font-size: 1rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ===================== تحميل الموديلات =====================
def _load_saved():
    """Load the committed artifacts and sanity-check them. Raises on any problem."""
    metrics = json.loads((MODEL_DIR / "metrics.json").read_text(encoding="utf-8"))
    reg = joblib.load(MODEL_DIR / "best_regressor.joblib")
    clf = joblib.load(MODEL_DIR / "classifier.joblib")
    km = joblib.load(MODEL_DIR / "kmeans.joblib")
    sc = joblib.load(MODEL_DIR / "scaler.joblib")
    # smoke test: catches pickles that load but break on a different scikit-learn
    probe = pd.DataFrame([dict(MedInc=5.2, HouseAge=35.0, AveRooms=5.6, AveBedrms=1.1,
                               Population=1800.0, AveOccup=2.8, Latitude=34.05, Longitude=-118.24)])
    X = sc.transform(add_features(probe)[metrics["features"]])
    reg.predict(X)
    clf.predict_proba(X)
    km.predict(X)
    for key in ("caps", "features", "dataset", "regression", "classification", "clustering"):
        metrics[key]
    return reg, clf, km, sc, metrics


@st.cache_resource(show_spinner=False)
def load_artifacts():
    try:
        return _load_saved()
    except Exception as exc:  # ModuleNotFoundError, version mismatch, missing/corrupt files
        print(f"[startup] saved artifacts unusable ({type(exc).__name__}: {exc}); retraining", flush=True)
    from src.train import train_artifacts
    with st.spinner("جاري تدريب النماذج من البيانات (مرة واحدة فقط)..."):
        return train_artifacts(DATA_PATH, MODEL_DIR, save=True)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


def predict_one(payload, reg, clf, km, sc, metrics):
    caps = {k: (v[0], v[1]) for k, v in metrics["caps"].items()}
    row = pd.DataFrame([{c: float(payload[c]) for c in RAW_COLS}])
    row = cap_outliers(row, caps)
    row = add_features(row)[metrics["features"]]
    X = sc.transform(row)

    price = float(reg.predict(X)[0])
    proba = float(clf.predict_proba(X)[0, 1])
    cluster = int(km.predict(X)[0])
    return price, proba, cluster


reg, clf, km, sc, metrics = load_artifacts()
best = metrics["regression"]["best_metrics"]
threshold = metrics["classification"]["threshold"]
profiles = {int(p["Cluster"]): p for p in metrics["clustering"]["profiles"]}

st.title("🏠 توقع أسعار العقارات في كاليفورنيا")
st.caption(
    f"موديل {metrics['regression']['best_model']} — R² = {best['R2']:.3f} — "
    f"متوسط الخطأ ≈ {best['MAE_usd']:,.0f} دولار | بيانات California Housing (20,640 بلوك سكني)"
)

tab_predict, tab_models, tab_segments, tab_data, tab_about = st.tabs(
    ["🔮 توقع سعر", "📊 مقارنة النماذج", "🗺️ شرائح السوق", "📁 البيانات", "ℹ️ عن المشروع"]
)

# ===================== 1) التوقع =====================
with tab_predict:
    st.subheader("بيانات العقار")
    st.write("أدخل خصائص البلوك السكني، والتطبيق يحسب السعر المتوقع والفئة والشريحة.")

    presets = {
        "منزل في لوس أنجلوس": dict(MedInc=5.2, HouseAge=35.0, AveRooms=5.6, AveBedrms=1.1,
                                    Population=1800.0, AveOccup=2.8, Latitude=34.05, Longitude=-118.24),
        "منزل في سان فرانسيسكو": dict(MedInc=8.3, HouseAge=42.0, AveRooms=6.1, AveBedrms=1.2,
                                       Population=1200.0, AveOccup=2.5, Latitude=37.77, Longitude=-122.42),
        "منزل في ساكرامنتو": dict(MedInc=3.4, HouseAge=25.0, AveRooms=5.2, AveBedrms=1.0,
                                   Population=2200.0, AveOccup=2.9, Latitude=38.58, Longitude=-121.49),
    }
    if "payload" not in st.session_state:
        st.session_state.payload = dict(presets["منزل في لوس أنجلوس"])

    cols = st.columns(3)
    preset_name = cols[0].selectbox("نموذج جاهز (اختياري)", ["—"] + list(presets))
    if preset_name != "—":
        st.session_state.payload = dict(presets[preset_name])

    p = st.session_state.payload
    c1, c2, c3, c4 = st.columns(4)
    p["MedInc"] = c1.number_input("متوسط دخل الأسرة (×10,000 $)", 0.5, 15.0, float(p["MedInc"]), 0.1)
    p["HouseAge"] = c2.number_input("متوسط عمر المنازل (سنة)", 1.0, 52.0, float(p["HouseAge"]), 1.0)
    p["AveRooms"] = c3.number_input("متوسط عدد الغرف", 2.0, 12.0, float(p["AveRooms"]), 0.1)
    p["AveBedrms"] = c4.number_input("متوسط غرف النوم", 0.8, 3.0, float(p["AveBedrms"]), 0.1)

    c5, c6, c7, c8 = st.columns(4)
    p["Population"] = c5.number_input("عدد سكان البلوك", 50.0, 8000.0, float(p["Population"]), 50.0)
    p["AveOccup"] = c6.number_input("متوسط أفراد الأسرة", 1.5, 6.0, float(p["AveOccup"]), 0.1)
    p["Latitude"] = c7.number_input("خط العرض (Latitude)", 32.5, 42.0, float(p["Latitude"]), 0.01)
    p["Longitude"] = c8.number_input("خط الطول (Longitude)", -124.5, -114.0, float(p["Longitude"]), 0.01)

    if st.button("احسب السعر المتوقع", type="primary", width="stretch"):
        price, proba, cluster = predict_one(p, reg, clf, km, sc, metrics)
        price_usd = price * metrics["dataset"]["target_unit_usd"]
        mae_usd = best["MAE_usd"]

        r1, r2, r3 = st.columns(3)
        r1.metric("السعر المتوقع", f"${price_usd:,.0f}",
                  help=f"النطاق المتوقع ± {mae_usd:,.0f} دولار (متوسط الخطأ على بيانات الاختبار)")
        r2.metric("الفئة", "غالي" if proba >= 0.5 else "مش غالي",
                  f"احتمال {proba:.0%}", delta_color="off")
        r3.metric("شريحة السوق", f"شريحة {cluster}",
                  f"متوسط سعرها {profiles[cluster]['mean_price_usd']:,.0f} $", delta_color="off")

        st.info(
            f"النطاق المتوقع: **${max(price_usd - mae_usd, 0):,.0f} – ${price_usd + mae_usd:,.0f}** "
            f"(حد الفصل بين غالي/مش غالي = ${threshold * metrics['dataset']['target_unit_usd']:,.0f})"
        )

        prof = profiles[cluster]
        st.write("**خصائص الشريحة اللي العقار ده أقرب ليها:**")
        st.dataframe(pd.DataFrame([{
            "عدد البلوكات": prof["n_blocks"],
            "متوسط السعر": f"${prof['mean_price_usd']:,.0f}",
            "متوسط الدخل (×10 آلاف)": round(prof["mean_income"], 2),
            "متوسط العمر": round(prof["mean_age"], 1),
            "متوسط الغرف": round(prof["mean_rooms"], 2),
            "متوسط أفراد الأسرة": round(prof["mean_occup"], 2),
            "المسافة لأقرب مدينة (كم)": round(prof["mean_city_dist"], 0),
        }]), hide_index=True, width="stretch")

    with st.expander("إزاي التطبيق بيحسب الرقم ده؟"):
        st.markdown(
            """
            1. بتتحول المدخلات لسطر بيانات واحد بنفس أعمدة التدريب.
            2. بتتقص القيم عند نفس حدود التدريب (منع اختلاف التوزيع).
            3. بتتحسب نفس الخصائص المشتقة: نسبة الغرف للفرد، نسبة غرف النوم، عدد الأسر، المسافة لأقرب مدينة.
            4. بتتحجّم بنفس `StandardScaler` اللي اتدرب على بيانات التدريب.
            5. الموديل بيتنبأ بالسعر، وموديل التصنيف بيحدد الفئة، والـ K-Means بيحدد الشريحة.
            """
        )

# ===================== 2) مقارنة النماذج =====================
with tab_models:
    st.subheader("الانحدار: مقارنة الخوارزميات")
    st.caption("النتائج من الـ Notebook — تدريب حقيقي، مفيش أرقام مكتوبة باليد.")

    cv_df = pd.DataFrame(metrics["regression"]["cv"]).rename(columns={
        "Model": "النموذج", "CV RMSE (mean)": "CV RMSE", "CV RMSE (std)": "انحراف معياري",
        "CV RMSE (USD)": "CV RMSE (دولار)"})
    test_df = pd.DataFrame(metrics["regression"]["test"]).rename(columns={
        "Model": "النموذج", "MAE": "MAE", "RMSE": "RMSE", "R2": "R²",
        "MAE (USD)": "MAE (دولار)", "RMSE (USD)": "RMSE (دولار)"})

    a, b = st.columns(2)
    with a:
        st.write("**Cross-Validation (5 طيات)**")
        st.dataframe(cv_df.style.format({"CV RMSE": "{:.4f}", "انحراف معياري": "{:.4f}",
                                         "CV RMSE (دولار)": "{:,.0f}"}),
                     hide_index=True, width="stretch")
    with b:
        st.write("**التقييم النهائي على بيانات الاختبار**")
        st.dataframe(test_df.style.format({"MAE": "{:.4f}", "RMSE": "{:.4f}", "R²": "{:.3f}",
                                           "MAE (دولار)": "{:,.0f}", "RMSE (دولار)": "{:,.0f}"}),
                     hide_index=True, width="stretch")

    st.bar_chart(cv_df.set_index("النموذج")["CV RMSE"])

    st.divider()
    st.subheader("التصنيف: غالي / مش غالي")
    cls_df = pd.DataFrame(metrics["classification"]["results"]).rename(columns={
        "Model": "النموذج", "Accuracy": "Accuracy", "Precision": "Precision",
        "Recall": "Recall", "F1": "F1", "ROC-AUC": "ROC-AUC"})
    st.dataframe(cls_df.style.format({c: "{:.3f}" for c in ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]}),
                 hide_index=True, width="stretch")
    st.caption(f"حد الفصل = وسيط سعر التدريب = ${threshold * 100_000:,.0f}")

    st.divider()
    st.subheader("الرسومات من الـ Notebook")
    figs = [
        ("05_model_comparison_cv.png", "مقارنة النماذج بالـ CV RMSE"),
        ("06_predicted_vs_actual.png", "القيم المتوقعة مقابل الحقيقية والبواقي"),
        ("07_feature_importance.png", "أهمية الخصائص"),
        ("08_classification.png", "مصفوفة الالتباس ومنحنيات ROC"),
    ]
    for fname, cap in figs:
        fp = FIG_DIR / fname
        if fp.exists():
            st.image(str(fp), caption=cap, width="stretch")

# ===================== 3) شرائح السوق =====================
with tab_segments:
    st.subheader(f"شرائح السوق (K-Means, k={metrics['clustering']['k']})")
    st.caption(f"Silhouette = {metrics['clustering']['silhouette']:.3f} — "
               "العدد اتختار بأعلى Silhouette مع تأكيد من منحنى Elbow.")

    prof_df = pd.DataFrame(metrics["clustering"]["profiles"]).rename(columns={
        "Cluster": "الشريحة", "n_blocks": "عدد البلوكات", "mean_price": "متوسط السعر (وحدة)",
        "mean_price_usd": "متوسط السعر (دولار)", "mean_income": "متوسط الدخل",
        "mean_age": "متوسط العمر", "mean_rooms": "متوسط الغرف",
        "mean_occup": "متوسط الأفراد", "mean_city_dist": "المسافة لأقرب مدينة (كم)"})
    st.dataframe(prof_df.style.format({
        "متوسط السعر (وحدة)": "{:.2f}", "متوسط السعر (دولار)": "{:,.0f}",
        "متوسط الدخل": "{:.2f}", "متوسط العمر": "{:.1f}", "متوسط الغرف": "{:.2f}",
        "متوسط الأفراد": "{:.2f}", "المسافة لأقرب مدينة (كم)": "{:.0f}"}),
        hide_index=True, width="stretch")

    c1, c2 = st.columns(2)
    for col, (fname, cap) in zip([c1, c2], [("09_clustering_selection.png", "اختيار عدد العناقيد"),
                                            ("10_clusters_pca.png", "العناقيد بعد PCA")]):
        fp = FIG_DIR / fname
        if fp.exists():
            col.image(str(fp), caption=cap, width="stretch")

    fp = FIG_DIR / "11_clusters_map.png"
    if fp.exists():
        st.image(str(fp), caption="الشرائح على خريطة كاليفورنيا", width="stretch")

# ===================== 4) البيانات =====================
with tab_data:
    st.subheader("البيانات المستخدمة")
    df = load_data()
    st.write(f"{len(df):,} صف × {df.shape[1]} عمود — California Housing (scikit-learn)")
    st.dataframe(df.head(200), width="stretch", height=320)

    st.subheader("خريطة الأسعار")
    sample = df.sample(n=min(3000, len(df)), random_state=42)
    st.map(sample, latitude="Latitude", longitude="Longitude", size=8, zoom=4)

    st.subheader("إحصاءات وصفية")
    st.dataframe(df.describe().T.round(2), width="stretch")

# ===================== 5) عن المشروع =====================
with tab_about:
    st.subheader("عن المشروع")
    st.markdown(
        f"""
        **مشروع 3 — توقع أسعار العقارات (House Price Prediction)** — كورس Machine Learning.

        - **البيانات:** California Housing المدمجة في scikit-learn ({metrics['dataset']['rows']:,} بلوك سكني،
          8 خصائص)، مصدرها تعداد 1990. السعر بوحدة 100,000 دولار.
        - **المعالجة:** تقسيم طبقي حسب الدخل → قص القيم الشاذة (1%–99% من التدريب) →
          هندسة خصائص (نسبة الغرف للفرد، نسبة غرف النوم، عدد الأسر، المسافة لأقرب مدينة) → StandardScaler.
        - **الانحدار:** مقارنة 6 نماذج + خط أساس بالمتوسط. الأفضل: **{metrics['regression']['best_model']}**
          بـ R² = {best['R2']:.3f} ومتوسط خطأ {best['MAE_usd']:,.0f} دولار.
        - **التصنيف:** غالي/مش غالي بحد وسيط السعر، أفضل موديل
          **{metrics['classification']['best_model']}**.
        - **التجميع:** K-Means بـ {metrics['clustering']['k']} شرائح، اختيار العدد بـ Silhouette + Elbow.
        - **القيود:** بيانات 1990، السعر مقصوص عند 500 ألف دولار، كل صف بلوك مش بيت واحد.

        **تشغيل التطبيق:** `streamlit run app/streamlit_app.py`
        """
    )
    st.caption("المرجع: Pace & Barry (1997), Sparse Spatial Autoregressions — عبر scikit-learn.")

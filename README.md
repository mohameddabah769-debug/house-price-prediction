# مشروع 3 — توقع أسعار العقارات (California Housing)

مشروع كورس Machine Learning: انحدار + تصنيف + تجميع على بيانات California Housing.

## النتيجة باختصار
- أفضل نموذج انحدار: **Hist Gradient Boosting** — R² = **0.853**، متوسط خطأ **29,564 دولار** (تحسّن 60% عن خط الأساس).
- أفضل نموذج تصنيف (غالي/مش غالي): **Hist Gradient Boosting** — Accuracy 90.8%، ROC-AUC 0.969.
- التجميع: **K-Means بـ 5 شرائح** (Silhouette 0.203).

## التشغيل
```bash
pip install -r requirements.txt
jupyter notebook notebooks/01_house_price_prediction.ipynb
streamlit run app/streamlit_app.py
```

## الهيكل
```
.
├── data/california_housing.csv          # البيانات (محفوظة محليًا)
├── notebooks/01_house_price_prediction.ipynb
├── src/features.py                      # هندسة الخصائص (مشتركة)
├── app/streamlit_app.py                 # تطبيق Streamlit
├── models/                              # الموديلات + metrics.json
├── reports/figures/                     # 11 رسمة من الـ Notebook
├── docs/project_guide_ar.md / .docx / .pdf   # دليل الشرح والمناقشة
└── requirements.txt
```

## البيانات
California Housing — 20,640 بلوك سكني × 8 خصائص، من scikit-learn (المصدر الأصلي: تعداد 1990، Pace & Barry 1997).
عمود الهدف `MedHouseVal` بوحدة 100,000 دولار.

## ملاحظات
- كل الأرقام ناتجة من تشغيل حقيقي؛ `models/metrics.json` بيتولد أوتوماتيك في آخر الـ Notebook.
- الـ Notebook بيشتغل من غير إنترنت بعد أول تحميل لأن البيانات محفوظة في `data/`.

import base64
import html

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from pathlib import Path
from urllib.parse import quote

# נתיבים יחסיים לתיקיית הפרויקט (app.py נמצא בתיקיית app/)
ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
DATA_PATH = ROOT / "data" / "library_data.csv"

REG_NAME = "Linear Regression"
CLF_NAME = "SVM (linear, C=100)"


@st.cache_resource
def load_models():
    """טוען את המודלים ואת פרמטרי העיבוד פעם אחת בלבד."""
    return {
        "reg": joblib.load(MODELS_DIR / "reg_linear.joblib"),
        "clf": joblib.load(MODELS_DIR / "clf_svm.joblib"),
        "labels": joblib.load(MODELS_DIR / "clf_label_names.joblib"),
        "prep": joblib.load(MODELS_DIR / "preprocessing.joblib"),
    }


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


def preprocess_new(raw, prep):
    """אותו עיבוד כמו באימון (מועתק מ-02_Preprocessing ואומת מול X_test)."""
    d = raw.copy()
    if "month" not in d:
        d["month"] = np.nan
    d[prep["num_missing_cols"]] = prep["num_imputer"].transform(d[prep["num_missing_cols"]])
    d[prep["cat_missing_cols"]] = prep["cat_imputer"].transform(d[prep["cat_missing_cols"]])
    d["book_age"] = prep["reference_year"] - d["year_published"]
    d["borrows_per_copy"] = (d["previous_month_borrows"] / d["available_copies"]).clip(
        upper=prep["upper_borrows_per_copy"])
    d["borrow_momentum"] = d["previous_month_borrows"] / (d["borrows_last_3_months"] / 3 + 1)
    d["condition_encoded"] = prep["cond_enc"].transform(d[["condition"]]).ravel()
    ohe_part = pd.DataFrame(prep["ohe"].transform(d[prep["ohe_cols"]]),
                            columns=prep["ohe"].get_feature_names_out(prep["ohe_cols"]),
                            index=d.index)
    scaled = pd.DataFrame(prep["scaler"].transform(d[prep["scale_cols"]]),
                          columns=prep["scale_cols"], index=d.index)
    return pd.concat([scaled, ohe_part], axis=1)[prep["feature_columns"]]


def predict(raw, models):
    """מקבל ספרים גולמיים ומחזיר טבלה עם תחזית ביקוש ורמת פופולריות."""
    X = preprocess_new(raw, models["prep"])
    demand = np.clip(models["reg"].predict(X), 0, None)   # חיתוך תחזיות שליליות ל-0
    level = models["clf"].predict(X)
    out = pd.DataFrame({
        "predicted_demand": demand,
        "predicted_level": [models["labels"][int(i)] for i in level],
    }, index=raw.index)
    return out


# ===================================================================
#  ממשק המשתמש: רכיבים ועמודים (העיצוב עצמו נמצא ב-style.css)
#  פלטה: ירוק-טורקיז כהה, טורקיז, כתום וקרם
# ===================================================================
CSS_PATH = Path(__file__).resolve().parent / "style.css"
FONT_PATH = Path(__file__).resolve().parent / "fonts" / "FtPilKahol2.ttf"   # גופן ההערות

DEEP = "#0B3D3B"        # ירוק-טורקיז כהה
DEEP2 = "#0F5552"
TEAL = "#1FA39F"        # טורקיז
ORANGE = "#D9480F"      # כתום (גוון אחד בכל האפליקציה)
INK = "#0B2B2A"

LEVEL_ORDER = ["Low", "Medium", "High"]
# גרדיאנט לכל רמה: Low טורקיז בהיר, Medium כתום, High טורקיז כהה
LEVEL_GRADIENT = {"Low": ("#5FAEA8", "#A7D8D2"), "Medium": ("#D9480F", "#FF7A2F"),
                  "High": ("#0B3D3B", "#14827C")}
LEVEL_CARD = {"Low": ("#3E8E89", "#5FAEA8"), "Medium": ("#B93C0A", "#E8590C"),
              "High": ("#0B3D3B", "#14827C")}

CONDITIONS = ["Poor", "Fair", "Good", "Excellent"]

FIELD_HEB = {
    "genre": "ז'אנר", "language": "שפה", "pages": "עמודים",
    "year_published": "שנת הוצאה", "author_popularity": "פופולריות המחבר",
    "available_copies": "עותקים זמינים", "previous_month_borrows": "השאלות בחודש הקודם",
    "borrows_last_3_months": "השאלות ב-3 חודשים", "borrows_last_6_months": "השאלות ב-6 חודשים",
    "avg_borrow_days": "משך השאלה ממוצע (ימים)", "condition": "מצב הספר", "month": "חודש",
}

# אייקונים חד-צבעיים (בסגנון Feather, רישיון MIT). נוצרים כתמונת SVG בצבע הנדרש
ICON_PATHS = {
    "book": '<path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"/>'
            '<path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"/>',
    "tag": '<path d="M20.59 13.41l-7.17 7.17a2 2 0 0 1-2.83 0L2 12V2h10l8.59 8.59a2 2 0 0 1 0 2.82z"/>'
           '<line x1="7" y1="7" x2="7.01" y2="7"/>',
    "trend": '<polyline points="23 6 13.5 15.5 8.5 10.5 1 18"/><polyline points="17 6 23 6 23 12"/>',
    "star": '<polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"/>',
    "zap": '<polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/>',
    "link": '<path d="M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71"/>'
            '<path d="M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71"/>',
}


def icon(name, color, size=24):
    """אייקון SVG חד-צבעי כתמונה (נטען כ-data URI, ללא תלות בגופנים)."""
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
           f'stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
           f'{ICON_PATHS[name]}</svg>')
    return f'<img src="data:image/svg+xml;utf8,{quote(svg)}" width="{size}" height="{size}" alt="">'


@st.cache_resource
def font_face_css():
    """כלל @font-face של הגופן FtPilKahol (הקובץ מוטמע כ-base64). אם הקובץ חסר, לא מוסיף כלום."""
    if not FONT_PATH.exists():
        return ""
    data = base64.b64encode(FONT_PATH.read_bytes()).decode()
    return ("@font-face { font-family: 'FtPilKahol'; font-weight: normal; "
            f"src: url(data:font/ttf;base64,{data}) format('truetype'); }}")


def apply_style():
    """טוען את הגופן המותאם ואת קובץ העיצוב style.css (בקריאה אחת, כדי לא להוסיף רווח בעמוד).
    חשוב: כל תג <style> מתחיל בשורה חדשה, אחרת מפענח ה-Markdown מציג את ה-CSS כטקסט."""
    css = CSS_PATH.read_text(encoding="utf-8")
    st.markdown(f"<style>{font_face_css()}</style>\n<style>\n{css}\n</style>", unsafe_allow_html=True)


def make_favicon():
    """סמל הכרטיסייה בדפדפן: עיגול חצי טורקיז (שמאל) וחצי כתום (ימין)."""
    from PIL import Image, ImageDraw
    size = 128
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    box = [4, 4, size - 4, size - 4]
    draw.pieslice(box, 90, 270, fill=TEAL)      # חצי שמאלי
    draw.pieslice(box, 270, 90, fill=ORANGE)    # חצי ימני
    return img


def hero(kicker, line1, line2, subtitle, chips=()):
    """כותרת גדולה בראש כל עמוד: שורה עליונה, כותרת בשתי שורות ותת-כותרת."""
    chips_html = "".join(f'<span class="chip">{html.escape(c)}</span>' for c in chips)
    st.markdown(
        '<div class="hero">'
        f'<div class="hero-kicker"><span>{html.escape(kicker)}</span><i class="hero-line"></i></div>'
        f'<div class="hero-title">{html.escape(line1)}<br>'
        f'<span class="hero-title-2">{html.escape(line2)}</span></div>'
        f'<div class="hero-sub">{html.escape(subtitle)}</div>{chips_html}</div>',
        unsafe_allow_html=True)


def section(title):
    """כותרת מקטע עם פס כתום."""
    st.markdown(f'<div class="section-title">{html.escape(title)}</div>', unsafe_allow_html=True)


def kpi(container, label, value, sub="", accent=TEAL, icon_html=""):
    """כרטיס נתון עם עיגול אייקון בגוון הצבע."""
    icon_block = (f'<div class="kpi-icon" style="background: {accent}26;">{icon_html}</div>'
                  if icon_html else "")
    container.markdown(
        f'<div class="kpi">{icon_block}'
        f'<div class="kpi-label">{html.escape(str(label))}</div>'
        f'<div class="kpi-value">{html.escape(str(value))}</div>'
        f'<div class="kpi-sub">{html.escape(str(sub))}</div></div>',
        unsafe_allow_html=True)


def card(key):
    """כרטיס לבן (container עם מסגרת). ה-key מפעיל את עיצוב ה-CSS."""
    return st.container(border=True, key=f"card_{key}")


def fmt_val(v):
    """מציג מספר שלם בלי '.0' (למשל שנת הוצאה 1982 ולא 1982.0)."""
    if isinstance(v, (float, np.floating)) and not np.isnan(v) and float(v).is_integer():
        return str(int(v))
    return str(v)


def hbars_html(items, fmt, unit, base=(DEEP2, TEAL), top=(ORANGE, "#FF7A2F")):
    """גרף עמודות אופקי ב-HTML עם גרדיאנט אמיתי. העמודה הגבוהה ביותר מודגשת בכתום."""
    vmax = max(v for _, v in items)
    rows = []
    for label, v in items:
        a, b = top if v == vmax else base
        rows.append(
            f'<div class="hbar-row" title="{html.escape(str(label))}: {fmt(v)} {unit}">'
            f'<div class="hbar-label">{html.escape(str(label))}</div>'
            f'<div class="hbar-track"><div class="hbar-fill" '
            f'style="width: {v / vmax * 100:.1f}%; background: linear-gradient(270deg, {a}, {b});">'
            f'{fmt(v)}</div></div></div>')
    return '<div class="hbars">' + "".join(rows) + "</div>"


def donut_html(counts, total):
    """דונאט ב-CSS (conic-gradient) עם גרדיאנט לכל רמה ומקרא."""
    stops, legend, start = [], [], 0.0
    for lvl in LEVEL_ORDER:
        share = counts[lvl] / total * 100
        a, b = LEVEL_GRADIENT[lvl]
        stops += [f"{a} {start:.2f}%", f"{b} {start + share:.2f}%"]
        start += share
        legend.append(
            f'<div class="legend-row"><span class="legend-dot" '
            f'style="background: linear-gradient(135deg, {a}, {b});"></span>'
            f'<span dir="ltr">{lvl}</span>'
            f'<span class="legend-val">{counts[lvl]} · {share:.1f}%</span></div>')
    return (f'<div class="donut-wrap"><div class="donut" '
            f'style="background: conic-gradient({", ".join(stops)});">'
            f'<div class="donut-center"><div class="donut-total">{total:,}</div>'
            f'<div class="donut-cap">ספרים</div></div></div>'
            f'<div class="legend">{"".join(legend)}</div></div>')


def style_fig(fig, height=340):
    """עיצוב אחיד לגרפי Plotly: רקע שקוף, בלי רשת כבדה, גופן אחיד."""
    fig.update_layout(
        template="simple_white", height=height, margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Heebo, Segoe UI, Arial, sans-serif", size=13, color=INK),
        legend_title_text="")
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#E4DED5")
    return fig


def show_chart(fig):
    """מציג גרף Plotly בלי סרגל הכלים (הריחוף נשאר פעיל)."""
    st.plotly_chart(fig, theme=None, config={"displayModeBar": False})


def num_input(container, label, col, df):
    """שדה מספרי עם טווח ברירת מחדל מהנתונים (min, max, חציון)."""
    s = df[col]
    lo, hi, mid = s.min(), s.max(), s.median()
    if (s.dropna() % 1 == 0).all():          # עמודה של מספרים שלמים
        return container.number_input(label, int(lo), int(hi), int(mid), step=1)
    return container.number_input(label, float(lo), float(hi), float(mid))


# ---------------------------- Dashboard ----------------------------
def month_chart(monthly):
    """גרף קו של שתי סדרות (בלי מילוי)."""
    fig = go.Figure()
    for name, color in [("השאלות בחודש הקודם", TEAL), ("ביקוש צפוי לחודש הבא", ORANGE)]:
        fig.add_trace(go.Scatter(x=monthly["month"], y=monthly[name], name=name,
                                 mode="lines+markers", line=dict(color=color, width=3),
                                 marker=dict(size=8)))
    fig.update_xaxes(dtick=1, title="חודש")
    fig.update_yaxes(title="ממוצע השאלות")
    fig.update_layout(legend=dict(orientation="h", y=1.12, x=0))
    return fig


def page_dashboard(df):
    hero("DASHBOARD", "הספרייה שלכם", "במספרים.",
         "תמונת מצב: ז'אנרים, רמות פופולריות והשאלות לאורך השנה",
         chips=[f"{len(df):,} ספרים", f"{df['genre'].nunique()} ז'אנרים", "2 מודלים"])

    # ---------- שורת נתונים ----------
    high_count = int((df["popularity_level"] == "High").sum())
    cols = st.columns(4)
    kpi(cols[0], "ספרים במאגר", f"{len(df):,}", "סך הכול", DEEP2, icon("book", DEEP2))
    kpi(cols[1], "ז'אנרים", df["genre"].nunique(), "קטגוריות שונות", TEAL, icon("tag", TEAL))
    kpi(cols[2], "ממוצע השאלות", f"{df['previous_month_borrows'].mean():.1f}",
        "לספר בחודש הקודם", ORANGE, icon("trend", ORANGE))
    kpi(cols[3], "ספרים ברמת High", f"{high_count / len(df) * 100:.1f}%",
        f"{high_count} מתוך {len(df):,}", DEEP, icon("star", DEEP))

    # ---------- ז'אנרים ורמות זה לצד זה ----------
    left, right = st.columns([3, 2])

    with left:
        with card("genres"):
            st.markdown("#### התפלגות לפי ז'אנר")
            sort_by = st.radio("מיון", ["לפי כמות", "לפי שם"], horizontal=True,
                               label_visibility="collapsed", key="genre_sort")
            counts = df["genre"].value_counts()
            counts = (counts.sort_values(ascending=False) if sort_by == "לפי כמות"
                      else counts.sort_index())
            st.markdown(hbars_html(list(counts.items()), lambda v: f"{int(v)}", "ספרים"),
                        unsafe_allow_html=True)

    with right:
        with card("levels"):
            st.markdown("#### רמות פופולריות")
            level_counts = df["popularity_level"].value_counts().reindex(LEVEL_ORDER).to_dict()
            st.markdown(donut_html(level_counts, len(df)), unsafe_allow_html=True)

    # ---------- השאלות לפי חודש ----------
    with card("months"):
        st.markdown("#### ממוצע השאלות לפי חודש")
        monthly = (df.dropna(subset=["month"])
                     .groupby("month")[["previous_month_borrows", "expected_demand_next_month"]]
                     .mean()
                     .rename(columns={"previous_month_borrows": "השאלות בחודש הקודם",
                                      "expected_demand_next_month": "ביקוש צפוי לחודש הבא"})
                     .reset_index())
        show_chart(style_fig(month_chart(monthly), 360))
        st.caption("שימו לב: ציר ה-Y אינו מתחיל באפס, ולכן התנודות נראות גדולות מכפי שהן.")

    # ---------- נתונים מעניינים ----------
    section("נתונים מעניינים")
    genre_demand = df.groupby("genre")["expected_demand_next_month"].mean()
    r = df["author_popularity"].corr(df["expected_demand_next_month"])
    strength = ("חלש מאוד" if abs(r) < 0.2 else "חלש" if abs(r) < 0.4
                else "בינוני" if abs(r) < 0.6 else "חזק")
    cols = st.columns(3)
    kpi(cols[0], "הז'אנר עם הביקוש הגבוה ביותר", genre_demand.idxmax(),
        f"ממוצע {genre_demand.max():.1f} השאלות", ORANGE, icon("zap", ORANGE))
    kpi(cols[1], "ספרים ברמת High", f"{high_count / len(df) * 100:.1f}%",
        f"{high_count} מתוך {len(df):,} ספרים", DEEP, icon("star", DEEP))
    kpi(cols[2], "קשר בין פופולריות המחבר לביקוש", f"{r:.2f}", f"קשר {strength}",
        TEAL, icon("link", TEAL))


# ------------------------- תחזית לספר -------------------------
def gauge(value, avg, axis_max):
    """מד שמשווה את התחזית לממוצע המאגר (הקו הכתום)."""
    fig = go.Figure(go.Indicator(
        mode="gauge+delta", value=float(value),
        delta={"reference": float(avg), "valueformat": ".1f"},
        gauge={"axis": {"range": [0, float(axis_max)]},
               "bar": {"color": TEAL}, "bgcolor": "#EDE8E0", "borderwidth": 0,
               "threshold": {"line": {"color": ORANGE, "width": 4}, "thickness": 0.85,
                             "value": float(avg)}}))
    fig.update_layout(height=230, margin=dict(l=20, r=20, t=20, b=0),
                      paper_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Heebo, Segoe UI, Arial, sans-serif", color=INK))
    return fig


def result_card(df, result, actual_demand=None, actual_level=None):
    """כרטיס התוצאה: המספר החזוי על רקע בצבע הרמה, מד ושמות המודלים."""
    demand = result["predicted_demand"]
    level = result["predicted_level"]
    avg = df["expected_demand_next_month"].mean()
    axis_max = max(df["expected_demand_next_month"].max(), demand) * 1.05
    c1, c2 = LEVEL_CARD[level]

    st.markdown(
        f'<div class="res-card" style="background: linear-gradient(135deg, {c1}, {c2});">'
        '<div class="res-label">תחזית השאלות לחודש הבא</div>'
        f'<div class="res-value">{demand:.1f}</div>'
        f'<div class="res-badge">רמת פופולריות צפויה · <span dir="ltr">{html.escape(level)}</span></div></div>',
        unsafe_allow_html=True)

    with card("gauge"):
        show_chart(gauge(demand, avg, axis_max))
        st.caption(f"הקו הכתום: ממוצע המאגר ({avg:.1f}). המספר במרכז: ההפרש ממנו.")
        if actual_demand is not None:
            st.caption(f"בפועל: {actual_demand:.0f} השאלות, רמה {actual_level}.")
        st.caption(f"מודל רגרסיה: {REG_NAME} | מודל סיווג: {CLF_NAME}")


def page_predict(df, models):
    hero("PREDICTION", "תחזית לכל ספר", "בלחיצה אחת.",
         "בחרו ספר קיים או הזינו ספר חדש וקבלו תחזית השאלות ורמת פופולריות",
         chips=[REG_NAME, CLF_NAME])
    mode = st.radio("מצב", ["ספר קיים", "ספר חדש"], horizontal=True, label_visibility="collapsed")
    left, right = st.columns(2)

    # ---------- ספר קיים ----------
    if mode == "ספר קיים":
        with left:
            with card("existing"):
                st.markdown("#### בחירת ספר")
                book_id = st.selectbox("מספר ספר (book_id)", sorted(df["book_id"].unique()))
                raw = df[df["book_id"] == book_id].head(1)
                details = raw.drop(columns=["book_id", "expected_demand_next_month",
                                            "popularity_level"]).iloc[0]
                table = pd.DataFrame({"שדה": [FIELD_HEB.get(c, c) for c in details.index],
                                      "ערך": [fmt_val(v) for v in details.values]})
                st.dataframe(table, hide_index=True, width="stretch")
        result = predict(raw, models).iloc[0]
        with right:
            result_card(df, result,
                        actual_demand=raw["expected_demand_next_month"].iloc[0],
                        actual_level=raw["popularity_level"].iloc[0])
        return

    # ---------- ספר חדש ----------
    prep = models["prep"]
    genres = list(prep["ohe"].categories_[0])       # הקטגוריות שהמודל מכיר
    languages = list(prep["ohe"].categories_[1])

    with left:
        with card("form"):
            st.markdown("#### פרטי הספר")
            with st.form("new_book", border=False):
                a, b = st.columns(2)
                genre = a.selectbox("ז'אנר", genres)
                language = b.selectbox("שפה", languages)
                condition = a.selectbox("מצב הספר", CONDITIONS, index=2)
                pages = num_input(b, "מספר עמודים", "pages", df)
                year = num_input(a, "שנת הוצאה", "year_published", df)
                author_pop = num_input(b, "פופולריות המחבר", "author_popularity", df)
                copies = num_input(a, "עותקים זמינים", "available_copies", df)
                days = num_input(b, "משך השאלה ממוצע (ימים)", "avg_borrow_days", df)
                prev = num_input(a, "השאלות בחודש הקודם", "previous_month_borrows", df)
                b3 = num_input(b, "השאלות ב-3 חודשים אחרונים", "borrows_last_3_months", df)
                b6 = num_input(a, "השאלות ב-6 חודשים אחרונים", "borrows_last_6_months", df)
                submitted = st.form_submit_button("הצג תחזית", type="primary")

    with right:
        if not submitted:
            with card("placeholder"):
                st.markdown("#### התחזית תופיע כאן")
                st.caption("מלאו את פרטי הספר ולחצו על ״הצג תחזית״.")
            return

        # אזהרה על קלט לא הגיוני: 3 חודשים לא יכולים להיות פחות מחודש אחד
        if b3 < prev:
            st.warning("הקלט נראה לא הגיוני: ההשאלות ב-3 חודשים צריכות להיות לפחות כמו בחודש "
                       "הקודם. התחזית עלולה להיות לא אמינה.")

        raw = pd.DataFrame([{
            "pages": pages, "year_published": year, "author_popularity": author_pop,
            "available_copies": copies, "previous_month_borrows": prev,
            "borrows_last_3_months": b3, "borrows_last_6_months": b6,
            "avg_borrow_days": days, "genre": genre, "language": language,
            "condition": condition,
        }])
        result = predict(raw, models).iloc[0]
        result_card(df, result)


# ------------------------ המלצות למנהל ------------------------
@st.cache_data
def predict_all(_models, df):
    """תחזית לכל הספרים (מחושבת פעם אחת)."""
    return pd.concat([df, predict(df, _models)], axis=1)


PODIUM_COLORS = [ORANGE, DEEP2, TEAL]


def top_cards(rows, value_col, unit):
    """שלושת הראשונים כפודיום: מספר הדירוג בעיגול בצבע הפלטה."""
    cols = st.columns(3)
    for i, (_, r) in enumerate(rows.head(3).iterrows()):
        color = PODIUM_COLORS[i]
        rank = f'<b style="font-size: 24px; color: {color};">{i + 1}</b>'
        kpi(cols[i], f"ספר {int(r['book_id'])} · {r['genre']}",
            f"{r[value_col]:.1f}", unit, color, rank)


def show_table(table, max_demand):
    """טבלה עם כותרות בעברית ופס התקדמות לתחזית."""
    config = {
        "book_id": st.column_config.NumberColumn("ספר", format="%d"),
        "genre": st.column_config.TextColumn("ז'אנר"),
        "available_copies": st.column_config.NumberColumn("עותקים זמינים", format="%.0f"),
        "previous_month_borrows": st.column_config.NumberColumn("השאלות בחודש הקודם", format="%.0f"),
        "predicted_demand": st.column_config.ProgressColumn(
            "תחזית לחודש הבא", format="%.1f", min_value=0, max_value=float(max_demand)),
        "predicted_level": st.column_config.TextColumn("רמת פופולריות צפויה"),
        "demand_per_copy": st.column_config.NumberColumn("תחזית לכל עותק", format="%.1f"),
        "change": st.column_config.NumberColumn("שינוי צפוי", format="%.1f"),
    }
    st.dataframe(table, column_config=config, hide_index=True, width="stretch")


def page_recommend(df, models):
    hero("RECOMMENDATIONS", "המלצות למנהל", "לחודש הבא.",
         "אילו ספרים וז'אנרים דורשים תשומת לב בחודש הבא, לפי התחזיות של המודלים",
         chips=[f"תחזיות ל-{len(df):,} ספרים"])
    full = predict_all(models, df)
    max_demand = full["predicted_demand"].max()
    n = st.slider("כמה ספרים להציג בכל טבלה", 5, 30, 10)

    base = ["book_id", "genre", "available_copies", "previous_month_borrows",
            "predicted_demand", "predicted_level"]

    tab1, tab2, tab3, tab4 = st.tabs(["מבוקשים במיוחד", "הגדלת מלאי",
                                      "ירידה בביקוש", "ז'אנרים מבוקשים"])

    # 1. ספרים צפויים להיות מבוקשים במיוחד
    with tab1:
        st.caption("הספרים עם תחזית ההשאלות הגבוהה ביותר לחודש הבא.")
        rows = full.nlargest(n, "predicted_demand")
        top_cards(rows, "predicted_demand", "השאלות צפויות")
        show_table(rows[base], max_demand)

    # 2. ספרים שכדאי להגדיל להם מלאי (תחזית גבוהה ביחס לעותקים)
    with tab2:
        st.caption("תחזית ההשאלות לכל עותק זמין. ערך גבוה מעיד על ביקוש שהמלאי הנוכחי לא יספק.")
        stock = full.assign(demand_per_copy=full["predicted_demand"] / full["available_copies"])
        rows = stock.nlargest(n, "demand_per_copy")
        top_cards(rows, "demand_per_copy", "השאלות צפויות לעותק")
        show_table(rows[base + ["demand_per_copy"]], max_demand)

    # 3. ספרים בירידה בביקוש (תחזית נמוכה מההשאלות בחודש הקודם)
    with tab3:
        st.caption("הספרים שבהם התחזית נמוכה ביותר ביחס להשאלות בחודש הקודם.")
        st.caption("שימו לב: המודל נוטה להמעיט בתחזית של ספרים פופולריים מאוד, "
                   "ולכן חלק מהירידות עלולות לנבוע מהטיית המודל ולא מירידה אמיתית בביקוש.")
        decline = full.assign(change=full["predicted_demand"] - full["previous_month_borrows"])
        rows = decline.nsmallest(n, "change")
        top_cards(rows, "change", "שינוי מול החודש הקודם")
        show_table(rows[base + ["change"]], max_demand)

    # 4. ז'אנרים עם ביקוש גבוה (ממוצע התחזית)
    with tab4:
        st.caption("ממוצע התחזית לחודש הבא בכל ז'אנר.")
        genre_avg = (full.groupby("genre")["predicted_demand"].mean()
                         .sort_values(ascending=False))
        with card("genre_demand"):
            st.markdown(hbars_html(list(genre_avg.items()), lambda v: f"{v:.1f}", "השאלות",
                                   base=(ORANGE, "#FF7A2F"), top=(DEEP, DEEP2)),
                        unsafe_allow_html=True)


# ------------------------------ main ------------------------------
NAV_LABELS = ["Dashboard", "תחזית לספר", "המלצות למנהל"]


def main():
    st.set_page_config(page_title="Smart Library", page_icon=make_favicon(),
                       layout="wide", initial_sidebar_state="collapsed")
    apply_style()
    df = load_data()
    models = load_models()

    # רצועת ניווט עליונה: שם המערכת מצד אחד, כפתורי העמודים במרכז
    with st.container(key="topbar"):
        c_brand, c_nav, _ = st.columns([1, 2, 1], vertical_alignment="center")
        c_brand.markdown('<div class="brand"><div class="brand-name">Smart<span>Library</span></div></div>',
                         unsafe_allow_html=True)
        choice = c_nav.segmented_control("ניווט", NAV_LABELS, default=NAV_LABELS[0],
                                         key="nav", label_visibility="collapsed")
    choice = choice or NAV_LABELS[0]      # אם בוטלה הבחירה, חוזרים ל-Dashboard

    if choice == NAV_LABELS[0]:
        page_dashboard(df)
    elif choice == NAV_LABELS[1]:
        page_predict(df, models)
    else:
        page_recommend(df, models)


if __name__ == "__main__":
    main()

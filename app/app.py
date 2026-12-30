import html
import os
import re
import sys
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from src.preprocessing import clean_text

ROUTING_MODEL_PATH = os.path.join(ROOT_DIR, "models", "routing_model.joblib")
URGENCY_MODEL_PATH = os.path.join(ROOT_DIR, "models", "urgency_model.joblib")
FEEDBACK_LOG_PATH = os.path.join(ROOT_DIR, "data", "feedback_log.csv")

DEPARTMENTS = [
    "المياه", "الكهرباء", "الصرف الصحي",
    "النفايات", "الطرق", "التراخيص والرقابة"
]
URGENCY_LEVELS = ["عادي", "عاجل"]
CHANNELS = ["WhatsApp", "Phone", "Website", "Walk-in"]

OVERRIDE_REASONS = [
    "كلمة عامية أو غير مألوفة للنموذج",
    "الخطر أعلى أو أقل مما قدّره النظام",
    "الشكوى متداخلة بين قسمين",
    "نقص في تفاصيل الموقع أو السياق",
    "سبب آخر (مراجعة بشرية)"
]

SAMPLE_COMPLAINTS = {
    "انفجار مياه (عاجل)": "انفجار خط مياه رئيسي أمام المدرسة في حي الرمال والمياه تغرق الشارع بالكامل",
    "ماس كهربائي (منخفض الثقة)": "اشعر ان هنالك ماس كهربائي في الطريق",
    "جمع نفايات (عادي)": "سيارة جمع النفايات لم تمر على حي النصر منذ يومين ونحتاج حاوية إضافية",
    "طفح صرف صحي (عاجل)": "طفح مجاري كامل يغرق الشارع ويمنع حركة السكان مع روائح خانقة"
}

st.set_page_config(
    page_title="منصة توجيه شكاوى البلدية",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# تنسيق CSS احترافي يدعم العربية (RTL) والخط والبطاقات
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Cairo', sans-serif !important;
        direction: rtl;
        text-align: right;
    }
    .status-bar {
        background: #f8fafc;
        border: 1px solid #cbd5e1;
        border-radius: 10px;
        padding: 0.45rem 1rem;
        font-size: 0.85rem;
        color: #334155;
        margin-bottom: 1rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .status-dot {
        height: 9px;
        width: 9px;
        background-color: #16a34a;
        border-radius: 50%;
        display: inline-block;
        margin-left: 6px;
    }
    .hero-header {
        background: linear-gradient(135deg, #0f2c59 0%, #1d5b79 100%);
        color: white;
        padding: 1.5rem 2rem;
        border-radius: 14px;
        margin-bottom: 1.3rem;
        box-shadow: 0 4px 14px rgba(15, 44, 89, 0.15);
    }
    .hero-header h1 {
        color: white !important;
        margin: 0;
        font-size: 1.8rem;
        font-weight: 700;
    }
    .hero-header p {
        color: #dbeafe;
        margin: 0.35rem 0 0 0;
        font-size: 0.96rem;
    }
    .kpi-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        box-shadow: 0 2px 6px rgba(0,0,0,0.04);
        margin-bottom: 0.8rem;
    }
    .kpi-label {
        font-size: 0.84rem;
        color: #64748b;
        margin-bottom: 0.2rem;
    }
    .kpi-value {
        font-size: 1.45rem;
        font-weight: 700;
        color: #0f172a;
    }
    .badge-urgent {
        display: inline-block;
        background: #fee2e2;
        color: #b91c1c;
        padding: 0.2rem 0.75rem;
        border-radius: 999px;
        font-size: 0.85rem;
        font-weight: 700;
    }
    .badge-normal {
        display: inline-block;
        background: #dcfce7;
        color: #15803d;
        padding: 0.2rem 0.75rem;
        border-radius: 999px;
        font-size: 0.85rem;
        font-weight: 700;
    }
    .highlight-box {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-right: 4px solid #1d5b79;
        border-radius: 10px;
        padding: 0.9rem 1.1rem;
        line-height: 2;
        font-size: 1rem;
        margin-bottom: 0.8rem;
    }
    .hl-word {
        background: #dbeafe;
        color: #1e3a8a;
        padding: 0.1rem 0.35rem;
        border-radius: 6px;
        font-weight: 700;
    }
    .citizen-box {
        background: #f0fdf4;
        border: 1px solid #bbf7d0;
        border-right: 4px solid #16a34a;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        font-size: 0.94rem;
        line-height: 1.8;
        color: #14532d;
    }
    .chip {
        display: inline-block;
        background: #eff6ff;
        color: #1d4ed8;
        border: 1px solid #bfdbfe;
        padding: 0.2rem 0.7rem;
        border-radius: 999px;
        margin: 0.18rem;
        font-size: 0.82rem;
        font-weight: 600;
    }
    </style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_models():
    routing_model = joblib.load(ROUTING_MODEL_PATH)
    urgency_model = joblib.load(URGENCY_MODEL_PATH)
    return routing_model, urgency_model


def get_model_size_kb():
    total = 0
    for p in [ROUTING_MODEL_PATH, URGENCY_MODEL_PATH]:
        if os.path.exists(p):
            total += os.path.getsize(p)
    return total / 1024


def load_feedback_log():
    if os.path.exists(FEEDBACK_LOG_PATH):
        return pd.read_csv(FEEDBACK_LOG_PATH, encoding="utf-8-sig")
    return pd.DataFrame()


def save_feedback(row_dict):
    os.makedirs(os.path.dirname(FEEDBACK_LOG_PATH), exist_ok=True)
    new_df = pd.DataFrame([row_dict])
    if os.path.exists(FEEDBACK_LOG_PATH):
        new_df.to_csv(FEEDBACK_LOG_PATH, mode="a", header=False, index=False, encoding="utf-8-sig")
    else:
        new_df.to_csv(FEEDBACK_LOG_PATH, index=False, encoding="utf-8-sig")


def get_top_keywords(pipeline, clean_complaint, predicted_class, top_n=6):
    prep = pipeline.named_steps["prep"]
    clf = pipeline.named_steps["clf"]
    vectorizer = prep.named_transformers_["text"]

    feature_names = vectorizer.get_feature_names_out()
    class_idx = list(clf.classes_).index(predicted_class)
    coefs = clf.coef_[class_idx][:len(feature_names)]

    tokens = set(clean_complaint.split())
    contributions = []
    for word in tokens:
        idx = vectorizer.vocabulary_.get(word)
        if idx is not None and coefs[idx] > 0:
            contributions.append((word, float(coefs[idx])))

    contributions.sort(key=lambda x: x[1], reverse=True)
    return contributions[:top_n]


def highlight_text(original_text, top_words):
    """تمييز الكلمات المؤثرة داخل النص الأصلي بأمان عبر مقارنة مبسطة للنص المنظف."""
    if not top_words:
        return html.escape(original_text)

    important_set = {w for w, _ in top_words}
    tokens = original_text.split()
    out_tokens = []
    for tok in tokens:
        norm_tok = clean_text(tok)
        if norm_tok and any(part in important_set for part in norm_tok.split()):
            out_tokens.append(f'<span class="hl-word">{html.escape(tok)}</span>')
        else:
            out_tokens.append(html.escape(tok))
    return " ".join(out_tokens)


def generate_citizen_message(ticket_id, dept, urgency, top_words):
    reason_words = "، ".join([w for w, _ in top_words[:3]])
    urgency_note = (
        "تم وسمها كحالة **عاجلة** لسلامتكم وسيتم إعطاؤها أولوية المتابعة الميدانية."
        if urgency == "عاجل"
        else "تم إدراجها ضمن جدول المتابعة الاعتيادي."
    )
    reason_line = (
        f"بناءً على المؤشرات الواردة في رسالتكم (مثل: {reason_words})، "
        if reason_words else ""
    )
    return (
        f"مرحباً بكم، تم استلام شكواكم برقم متابعة **{ticket_id}**.\n\n"
        f"{reason_line}تم تحويلها إلى قسم **{dept}**، و{urgency_note}\n\n"
        f"*ملاحظة شفافية:* تم تقديم هذه التوصية بمساعدة نظام فرز آلي وراجَعها موظف مختص. "
        f"إذا كنتم ترون أن التصنيف غير دقيق، يمكنكم الرد على هذه الرسالة بطلب إعادة مراجعة بشرية مجانية."
    )


def main():
    model_size_kb = get_model_size_kb()
    log_df = load_feedback_log()

    # الشريط الجانبي (Sidebar)
    with st.sidebar:
        st.markdown("### ⚙️ إعدادات الحوكمة")
        conf_threshold = st.slider(
            "عتبة الثقة للمراجعة البشرية:",
            min_value=0.50, max_value=0.95, value=0.80, step=0.05
        )
        st.caption("أي توصية ثقتها أقل من العتبة تُعلّم تلقائياً كمراجعة يدوية إلزامية.")

        st.divider()
        st.markdown("### 📈 مؤشرات السجل السريعة")
        if not log_df.empty:
            total_logged = len(log_df)
            accepted_rate = log_df["model_accepted"].mean() * 100
            st.metric("إجمالي الحالات المراجعة", total_logged)
            st.metric("معدل قبول توصية النظام", f"{accepted_rate:.1f}%")
            if total_logged >= 5 and accepted_rate >= 95:
                st.warning("⚠️ تنبيه انحياز الأتمتة: معدل القبول مرتفع جداً — تأكد من مراجعة الحالات بعناية.")
        else:
            st.info("لا توجد حالات مسجلة بعد.")

        st.divider()
        st.markdown("### ℹ️ معلومات التشغيل")
        st.caption(f"• حجم النموذجين معاً: **{model_size_kb:.1f} KB**\n• يعمل محلياً بالكامل (Offline)\n• مصمم لظروف انقطاع الكهرباء وضعف الإنترنت")

    # شريط الحالة العلوي (Offline-Ready Status Bar)
    last_ms = st.session_state.get("last_latency_ms", None)
    latency_txt = f"زمن آخر استدلال: **{last_ms:.1f} مللي ثانية**" if last_ms is not None else "جاهز للاستدلال الفوري"
    st.markdown(f"""
        <div class="status-bar">
            <div><span class="status-dot"></span><b>الوضع المحلي نشط (Offline-Ready)</b> — لا يتم إرسال أي بيانات لخوادم خارجية</div>
            <div>{latency_txt} | حجم النماذج: {model_size_kb:.0f} KB</div>
        </div>
    """, unsafe_allow_html=True)

    # الترويسة الرئيسية
    st.markdown("""
        <div class="hero-header">
            <h1>🏛️ منصة توجيه شكاوى البلدية واكتشاف الحالات العاجلة</h1>
            <p>نظام دعم قرار شفاف لموظفي الخدمة العامة — الذكاء الاصطناعي يوصي ويشرح، والموظف يتخذ القرار النهائي</p>
        </div>
    """, unsafe_allow_html=True)

    try:
        routing_model, urgency_model = load_models()
    except Exception as e:
        st.error(f"تعذر تحميل النماذج. تأكد من تشغيل src/train.py أولاً.\nالتفاصيل: {e}")
        return

    tab_analyze, tab_audit, tab_monitor = st.tabs([
        "📝 تحليل وتوجيه شكوى",
        "📋 سجل القرارات والتدقيق",
        "📊 لوحة المراقبة والعدالة"
    ])

    # ========================= التبويب 1: التحليل والتوجيه =========================
    with tab_analyze:
        col_input, col_output = st.columns([1.0, 1.25], gap="large")

        with col_input:
            st.markdown("#### 1️⃣ إدخال بيانات الشكوى")
            st.caption("اختر مثالاً سريعاً للتجربة أو اكتب شكوى جديدة:")

            if "complaint_draft" not in st.session_state:
                st.session_state["complaint_draft"] = ""

            sample_cols = st.columns(2)
            for idx, (label, text) in enumerate(SAMPLE_COMPLAINTS.items()):
                if sample_cols[idx % 2].button(label, use_container_width=True):
                    st.session_state["complaint_draft"] = text

            with st.form("complaint_form"):
                complaint_text = st.text_area(
                    "نص الشكوى (باللغة العربية):",
                    value=st.session_state["complaint_draft"],
                    placeholder="اكتب تفاصيل الشكوى وموقعها هنا...",
                    height=135
                )
                channel = st.selectbox("قناة الإرسال:", CHANNELS)
                submitted = st.form_submit_button(
                    "🔍 تحليل الشكوى وإصدار التوصية",
                    type="primary",
                    use_container_width=True
                )

            if submitted:
                if not complaint_text.strip():
                    st.warning("الرجاء إدخال نص الشكوى أولاً.")
                else:
                    t0 = time.perf_counter()
                    cleaned = clean_text(complaint_text)
                    input_df = pd.DataFrame([{"clean_text": cleaned, "channel": channel}])

                    dept_probs = routing_model.predict_proba(input_df)[0]
                    dept_classes = list(routing_model.classes_)
                    ranked_idx = np.argsort(dept_probs)[::-1]
                    top_depts = [(dept_classes[i], float(dept_probs[i])) for i in ranked_idx[:3]]

                    urg_pred = urgency_model.predict(input_df)[0]
                    urg_probs = urgency_model.predict_proba(input_df)[0]
                    urg_conf = float(np.max(urg_probs))

                    top_words = get_top_keywords(routing_model, cleaned, top_depts[0][0], top_n=6)
                    latency_ms = (time.perf_counter() - t0) * 1000
                    st.session_state["last_latency_ms"] = latency_ms

                    ticket_id = f"CMP-{datetime.now().strftime('%H%M%S')}"
                    st.session_state["last_result"] = {
                        "ticket_id": ticket_id,
                        "complaint_text": complaint_text,
                        "channel": channel,
                        "dept_pred": top_depts[0][0],
                        "dept_conf": top_depts[0][1],
                        "top_depts": top_depts,
                        "urg_pred": urg_pred,
                        "urg_conf": urg_conf,
                        "top_words": top_words,
                        "latency_ms": latency_ms
                    }
                    st.rerun()

        with col_output:
            st.markdown("#### 2️⃣ نتيجة التحليل وتوصية النظام")
            if "last_result" not in st.session_state:
                st.info("أدخل نص شكوى على اليمين واضغط **تحليل الشكوى** لعرض التوصية، التمييز النصي للكلمات المؤثرة، والرسالة المقترحة للمواطن.")
            else:
                res = st.session_state["last_result"]

                k1, k2 = st.columns(2)
                with k1:
                    st.markdown(f"""
                        <div class="kpi-card">
                            <div class="kpi-label">القسم المقترح ({res['ticket_id']})</div>
                            <div class="kpi-value">{res['dept_pred']}</div>
                            <div class="kpi-label">نسبة الثقة: <b>{res['dept_conf']*100:.1f}%</b></div>
                        </div>
                    """, unsafe_allow_html=True)
                with k2:
                    badge_cls = "badge-urgent" if res["urg_pred"] == "عاجل" else "badge-normal"
                    st.markdown(f"""
                        <div class="kpi-card">
                            <div class="kpi-label">درجة الاستعجال</div>
                            <div class="kpi-value"><span class="{badge_cls}">{res['urg_pred']}</span></div>
                            <div class="kpi-label">نسبة الثقة: <b>{res['urg_conf']*100:.1f}%</b></div>
                        </div>
                    """, unsafe_allow_html=True)

                if res["dept_conf"] < conf_threshold or res["urg_conf"] < conf_threshold:
                    st.warning(
                        f"⚠️ **مطلوب مراجعة بشرية دقيقة:** نسبة الثقة أقل من العتبة ({conf_threshold*100:.0f}%). "
                        f"راجع أفضل 3 أقسام مرشحة أدناه."
                    )
                elif res["urg_pred"] == "عاجل":
                    st.error("🚨 **حالة مصنّفة كعاجلة:** وفق سياسة البلدية، يجب أن يراجعها موظف مختص فوراً.")

                # تلوين الكلمات المؤثرة داخل نص الشكوى الأصلي
                st.markdown("**🔍 تفسير القرار داخل نص الشكوى (In-Text Highlighting):**")
                hl_html = highlight_text(res["complaint_text"], res["top_words"])
                st.markdown(f'<div class="highlight-box">{hl_html}</div>', unsafe_allow_html=True)

                if res["top_words"]:
                    chips_html = "".join(
                        [f'<span class="chip">{w} ({score:.2f})</span>' for w, score in res["top_words"]]
                    )
                    st.markdown(chips_html, unsafe_allow_html=True)

                with st.expander("📊 توزيع احتمالات أقرب 3 أقسام مرشحة", expanded=(res["dept_conf"] < conf_threshold)):
                    for dept_name, prob in res["top_depts"]:
                        st.write(f"**{dept_name}** — `{prob*100:.1f}%`")
                        st.progress(min(max(prob, 0.0), 1.0))

                st.divider()

                # قرار الموظف النهائي (Human-in-the-loop)
                st.markdown("#### 3️⃣ قرار الموظف النهائي (Human-in-the-loop)")
                d1, d2 = st.columns(2)
                with d1:
                    final_dept = st.selectbox(
                        "اعتماد أو تعديل القسم:",
                        DEPARTMENTS,
                        index=DEPARTMENTS.index(res["dept_pred"]) if res["dept_pred"] in DEPARTMENTS else 0
                    )
                with d2:
                    final_urg = st.selectbox(
                        "اعتماد أو تعديل الاستعجال:",
                        URGENCY_LEVELS,
                        index=URGENCY_LEVELS.index(res["urg_pred"]) if res["urg_pred"] in URGENCY_LEVELS else 0
                    )

                is_override = (final_dept != res["dept_pred"]) or (final_urg != res["urg_pred"])
                override_reason = ""
                if is_override:
                    override_reason = st.selectbox(
                        "سبب تعديل قرار النظام (مهم لإعادة التدريب):",
                        OVERRIDE_REASONS
                    )

                if st.button("💾 اعتماد وحفظ القرار في سجل التدقيق", use_container_width=True):
                    save_feedback({
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "ticket_id": res["ticket_id"],
                        "channel": res["channel"],
                        "complaint_text": res["complaint_text"],
                        "predicted_department": res["dept_pred"],
                        "predicted_urgency": res["urg_pred"],
                        "department_confidence": round(res["dept_conf"], 4),
                        "urgency_confidence": round(res["urg_conf"], 4),
                        "final_department": final_dept,
                        "final_urgency": final_urg,
                        "model_accepted": not is_override,
                        "override_reason": override_reason if is_override else "—"
                    })
                    if not is_override:
                        st.success("✅ تم اعتماد توصية النظام وحفظها في سجل التدقيق.")
                    else:
                        st.success("✅ تم حفظ تعديلك مع سببه لاستخدامه في تحسين النموذج مستقبلاً.")
                    st.rerun()

                # رسالة شرح جاهزة للمواطن (Transparency & Contestability)
                st.divider()
                st.markdown("#### 4️⃣ رسالة الشرح الجاهزة للمواطن (Citizen-Facing Explanation)")
                citizen_msg = generate_citizen_message(
                    res["ticket_id"], final_dept, final_urg, res["top_words"]
                )
                st.markdown(f'<div class="citizen-box">{citizen_msg.replace(chr(10), "<br>")}</div>', unsafe_allow_html=True)

    # ========================= التبويب 2: سجل القرارات =========================
    with tab_audit:
        st.markdown("#### 📋 سجل التدقيق والتغذية الراجعة (`data/feedback_log.csv`)")
        if log_df.empty:
            st.info("لم يتم تسجيل أي قرارات بعد. جرّب تحليل شكوى واعتمادها من التبويب الأول.")
        else:
            st.dataframe(log_df, use_container_width=True, hide_index=True)

    # ========================= التبويب 3: المراقبة والعدالة =========================
    with tab_monitor:
        st.markdown("#### 📊 لوحة مراقبة الأداء، العدالة بين القنوات، وانحياز الأتمتة")
        if log_df.empty:
            st.info("عندما يبدأ الموظفون بحفظ قراراتهم في التبويب الأول، ستظهر هنا إحصائيات العدالة ومعدل القبول تلقائياً.")
        else:
            m1, m2, m3 = st.columns(3)
            total = len(log_df)
            acc_rate = log_df["model_accepted"].mean() * 100
            override_cnt = int((~log_df["model_accepted"]).sum())

            m1.metric("إجمالي القرارات المسجلة", total)
            m2.metric("معدل موافقة الموظفين", f"{acc_rate:.1f}%")
            m3.metric("عدد التعديلات البشرية", override_cnt)

            st.divider()
            st.markdown("##### معدل قبول توصيات النظام حسب قناة الإرسال (Channel Fairness)")
            ch_stats = (
                log_df.groupby("channel")["model_accepted"]
                .agg(["count", "mean"])
                .rename(columns={"count": "العدد", "mean": "نسبة القبول"})
            )
            ch_stats["نسبة القبول"] = (ch_stats["نسبة القبول"] * 100).round(1)
            st.bar_chart(ch_stats["نسبة القبول"])
            st.dataframe(ch_stats, use_container_width=True)

            if "override_reason" in log_df.columns and override_cnt > 0:
                st.markdown("##### أبرز أسباب تعديل الموظفين لتوصيات النظام")
                reasons = log_df[log_df["model_accepted"] == False]["override_reason"].value_counts()
                st.bar_chart(reasons)


if __name__ == "__main__":
    main()
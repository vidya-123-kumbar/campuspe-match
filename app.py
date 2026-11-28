"""Basic UI:  python -m streamlit run app.py"""
import html
import io
import json

import streamlit as st
from predict import predict

st.set_page_config(page_title="Candidate-Job Match", page_icon="🎯", layout="wide")

# ----------------------------------------------------------------------------- styling
st.markdown("""
<style>
.block-container {padding-top: 1.5rem; max-width: 1250px;}
.hero {background: linear-gradient(120deg,#4f46e5 0%,#7c3aed 55%,#db2777 100%);
       padding: 28px 34px; border-radius: 18px; color: #fff; margin-bottom: 18px;}
.hero h1 {margin: 0; font-size: 2.1rem; color: #fff;}
.hero p {margin: 6px 0 0 0; opacity: .92; font-size: 1.02rem; color: #fff;}
.card {background: #ffffff; color: #1f2937; border: 1px solid #e5e7eb; border-radius: 16px;
       padding: 20px 22px; box-shadow: 0 4px 14px rgba(0,0,0,.06); margin-bottom: 14px;}
.card h4 {margin: 0 0 10px 0; color: #111827;}
.badge {display:inline-block; padding: 7px 18px; border-radius: 999px; font-weight: 700; font-size: 1.05rem; color:#fff;}
.pill {display:inline-block; padding: 4px 12px; border-radius: 999px; font-weight: 600; font-size: .85rem; margin-right: 6px;}
.chip {display:inline-block; padding: 5px 13px; border-radius: 999px; font-size: .88rem; font-weight: 600; margin: 3px 5px 3px 0;}
.chip.ok {background:#dcfce7; color:#166534;}
.chip.warn {background:#fef3c7; color:#92400e;}
.chip.bad {background:#fee2e2; color:#991b1b;}
.chip.info {background:#e0e7ff; color:#3730a3;}
.muted {color:#6b7280; font-size:.9rem;}
.gauge-wrap {display:flex; flex-direction:column; align-items:center; justify-content:center;}
.gauge {width:170px; height:170px; border-radius:50%; display:flex; align-items:center; justify-content:center;}
.gauge-inner {width:130px; height:130px; border-radius:50%; background:#fff; display:flex;
              flex-direction:column; align-items:center; justify-content:center;}
.gauge-score {font-size:2.5rem; font-weight:800; color:#111827; line-height:1;}
.gauge-sub {font-size:.75rem; color:#6b7280; margin-top:4px;}
.assess {border-left: 6px solid; padding: 10px 14px; border-radius: 8px; background:#f9fafb; color:#1f2937; margin-bottom:10px;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <h1>🎯 Candidate–Job Suitability</h1>
  <p>Upload a resume, paste a job description, and get an explainable match score with a reliability check.</p>
</div>
""", unsafe_allow_html=True)

SAMPLE_JD = """Job Title: Python Developer
Requirements:
- Python
- Django
- SQL
- REST API
- Git
- 0-1 years of experience
- Bachelor's degree required.
Nice to have:
- React
- Machine Learning"""
SAMPLE_RESUME = """Rohan Rao
Summary
Backend developer who enjoys building reliable web services.
Skills: Python, Django, SQL, REST APIs, Git, React, Pandas
Experience
Jan 2024 - Present  Acme Labs
Education
B.Tech in Computer Science, 2020 - 2024"""


def pdf_to_text(file):
    data = file.getvalue()
    try:
        import pdfplumber
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            text = "\n".join((p.extract_text() or "") for p in pdf.pages)
        if text.strip():
            return text
    except Exception:
        pass
    try:
        from pypdf import PdfReader
        return "\n".join((p.extract_text() or "") for p in PdfReader(io.BytesIO(data)).pages)
    except Exception:
        return ""


def load_sample():
    st.session_state["resume"] = SAMPLE_RESUME
    st.session_state["jd"] = SAMPLE_JD


def clear_all():
    st.session_state["resume"] = ""
    st.session_state["jd"] = ""


def esc(x):
    return html.escape(str(x))


def chips(items, kind):
    if not items:
        return '<span class="muted">none</span>'
    return "".join(f'<span class="chip {kind}">{esc(i)}</span>' for i in items)


# ----------------------------------------------------------------------------- inputs
st.session_state.setdefault("resume", "")
st.session_state.setdefault("jd", "")

b1, b2, _ = st.columns([1.3, 1, 6])
b1.button("✨ Load sample data", on_click=load_sample)
b2.button("🧹 Clear", on_click=clear_all)

c1, c2 = st.columns(2)
with c1:
    st.markdown("##### 📄 Resume")
    up = st.file_uploader("Upload resume PDF (optional)", type=["pdf"])
    if up is not None and st.session_state.get("_last_pdf") != up.name:
        text = pdf_to_text(up)
        st.session_state["_last_pdf"] = up.name
        if text.strip():
            st.session_state["resume"] = text
        else:
            st.warning("No text could be extracted from this PDF (it may be scanned or image-based). "
                       "Please paste the resume text instead.")
    st.text_area("Resume text", key="resume", height=300, placeholder="Paste resume text here or upload a PDF above…")
with c2:
    st.markdown("##### 💼 Job description")
    st.text_area("Job description text", key="jd", height=395, placeholder="Paste the job description here…")

go = st.button("🚀 Evaluate match", type="primary", use_container_width=True)

# ----------------------------------------------------------------------------- results
if go:
    resume, jd = st.session_state["resume"], st.session_state["jd"]
    if not resume.strip() or not jd.strip():
        st.error("Please provide both a resume and a job description.")
        st.stop()
    with st.spinner("Analysing…"):
        r = predict(resume, jd)

    score, label = r["matching_score"], r["suitability"]
    color = {"Suitable": "#16a34a", "Partially Suitable": "#f59e0b", "Unsuitable": "#dc2626"}[label]
    rel = r["reliability"]
    rel_color = {"high": "#16a34a", "medium": "#f59e0b", "low": "#dc2626"}[rel["level"]]
    probs = r["class_probabilities"]

    st.markdown("---")
    g, m = st.columns([1, 2.2])
    with g:
        st.markdown(
            f'<div class="card gauge-wrap"><div class="gauge" style="background: conic-gradient({color} {score}%, #e5e7eb 0);">'
            f'<div class="gauge-inner"><div class="gauge-score">{score:.0f}</div><div class="gauge-sub">out of 100</div></div></div></div>',
            unsafe_allow_html=True)
    with m:
        st.markdown(
            f'<div class="card"><span class="badge" style="background:{color}">{esc(label)}</span> '
            f'<span class="pill" style="background:{rel_color}22; color:{rel_color}">Reliability: {esc(rel["level"])}</span>'
            f'<span class="pill" style="background:#e0e7ff; color:#3730a3">Confidence {rel["model_confidence"]:.0%}</span>'
            f'<p style="margin:14px 0 6px 0"><b>Summary</b></p><p style="margin:0">{esc(r["explanation"])}</p></div>',
            unsafe_allow_html=True)
    for w in rel["warnings"]:
        st.warning(w)

    st.markdown("###### Class probabilities")
    p1, p2, p3 = st.columns(3)
    for col, name in zip((p1, p2, p3), ("Unsuitable", "Partially Suitable", "Suitable")):
        col.progress(min(max(probs[name], 0.0), 1.0), text=f"{name}: {probs[name]:.0%}")

    tab1, tab2, tab3, tab4 = st.tabs(["🧩 Skills", "🎓 Experience & Qualification", "📊 What drove the score", "🧾 Raw JSON"])

    with tab1:
        st.markdown(f'<div class="card"><h4>✅ Matched mandatory skills</h4>{chips(r["matched_skills"], "ok")}</div>', unsafe_allow_html=True)
        rel_items = [f'{d["required"]} ← {d["evidenced_by"]} ({d["similarity"]:.1f})' for d in r["related_skill_matches"]]
        st.markdown(f'<div class="card"><h4>🔁 Partial credit via related skills</h4>{chips(rel_items, "warn")}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="card"><h4>⭐ Nice-to-have skills found</h4>{chips(r["matched_preferred_skills"], "info")}</div>', unsafe_allow_html=True)
        miss = r["missing_mandatory_requirements"]
        st.markdown(f'<div class="card"><h4>❌ Missing mandatory requirements</h4>{chips([d["skill"] for d in miss], "bad")}</div>', unsafe_allow_html=True)
        if miss:
            st.caption("How to read these:")
            for d in miss:
                st.markdown(f"- **{d['skill']}** — `{d['status']}`: {d['interpretation']}")
        if r["unrecognised_resume_terms"]:
            st.markdown(f'<div class="card"><h4>❓ Unfamiliar terms in resume (not evaluated)</h4>{chips(r["unrecognised_resume_terms"], "info")}</div>', unsafe_allow_html=True)

    with tab2:
        status_style = {
            "meets": ("#16a34a", "✅ Meets requirement"),
            "entry_level_ok": ("#16a34a", "✅ Entry level accepted"),
            "no_requirement_stated": ("#6b7280", "ℹ️ No requirement stated"),
            "unknown_candidate_experience": ("#f59e0b", "❔ Unknown (not stated in resume)"),
            "unknown_candidate_education": ("#f59e0b", "❔ Unknown (not stated in resume)"),
            "below_requirement_confirmed": ("#dc2626", "⚠️ Below requirement (confirmed)"),
        }
        e, q = r["experience_assessment"], r["qualification_assessment"]
        ec, et = status_style.get(e["status"], ("#6b7280", e["status"]))
        qc, qt = status_style.get(q["status"], ("#6b7280", q["status"]))
        x1, x2 = st.columns(2)
        x1.markdown(f'<div class="card"><h4>💼 Experience</h4><div class="assess" style="border-color:{ec}"><b>{et}</b><br>{esc(e["detail"])}</div>'
                    f'<span class="muted">Candidate: {esc(e["candidate_years"])} yrs &nbsp;|&nbsp; Required: {esc(e["required_years"])} yrs</span></div>', unsafe_allow_html=True)
        x2.markdown(f'<div class="card"><h4>🎓 Qualification</h4><div class="assess" style="border-color:{qc}"><b>{qt}</b><br>{esc(q["detail"])}</div>'
                    f'<span class="muted">Candidate: {esc(q["candidate"])} &nbsp;|&nbsp; Required: {esc(q["required"])}</span></div>', unsafe_allow_html=True)
        st.info("**Missing information is not a mismatch.** “Unknown” means the resume did not say; “confirmed” means the resume states a lower value.")

    with tab3:
        st.caption("Score change when each group of evidence is neutralised (positive = pushed the score up).")
        for d in r["factor_impacts"]:
            v = d["score_impact"]
            c = "#16a34a" if v > 0.5 else ("#dc2626" if v < -0.5 else "#9ca3af")
            width = min(abs(v), 50) * 2
            st.markdown(
                f'<div style="display:flex;align-items:center;margin:8px 0">'
                f'<div style="width:130px;font-weight:600">{esc(d["factor"])}</div>'
                f'<div style="flex:1;background:#e5e7eb;border-radius:8px;height:16px"><div style="width:{width}%;background:{c};height:16px;border-radius:8px"></div></div>'
                f'<div style="width:70px;text-align:right;font-weight:700;color:{c}">{v:+.1f}</div></div>',
                unsafe_allow_html=True)
        st.caption(r["score_meaning"])

    with tab4:
        st.code(json.dumps(r, indent=2), language="json")
        st.download_button("⬇️ Download JSON", json.dumps(r, indent=2), file_name="prediction.json", mime="application/json")
"""Basic UI:  streamlit run app.py"""
import io, json
import streamlit as st
from predict import predict

st.set_page_config(page_title="Candidate-Job Match", layout="wide")
st.title("Candidate-Job Suitability")
st.caption("Paste or upload a resume, paste a job description, and press Evaluate.")

def pdf_to_text(file):
    try:
        import pdfplumber
        with pdfplumber.open(io.BytesIO(file.read())) as pdf:
            return "\n".join((p.extract_text() or "") for p in pdf.pages)
    except Exception:
        from pypdf import PdfReader
        file.seek(0)
        return "\n".join((p.extract_text() or "") for p in PdfReader(io.BytesIO(file.read())).pages)

c1, c2 = st.columns(2)
with c1:
    up = st.file_uploader("Resume PDF (optional)", type=["pdf"])
    text = pdf_to_text(up) if up else ""
    resume = st.text_area("Resume text", value=text, height=320)
with c2:
    jd = st.text_area("Job description", height=380)

if st.button("Evaluate", type="primary"):
    if not resume.strip() or not jd.strip():
        st.error("Please provide both a resume and a job description.")
        st.stop()
    r = predict(resume, jd)
    a, b, c = st.columns(3)
    a.metric("Matching score (0-100)", r["matching_score"])
    b.metric("Suitability", r["suitability"])
    c.metric("Reliability", r["reliability"]["level"])
    for w in r["reliability"]["warnings"]:
        st.warning(w)
    st.subheader("Explanation"); st.write(r["explanation"])
    l, rr = st.columns(2)
    with l:
        st.subheader("Matched skills"); st.write(", ".join(r["matched_skills"]) or "none")
        if r["related_skill_matches"]:
            st.caption("Partial credit via related skills"); st.table(r["related_skill_matches"])
        st.subheader("Missing mandatory requirements")
        st.table(r["missing_mandatory_requirements"]) if r["missing_mandatory_requirements"] else st.write("none")
    with rr:
        st.subheader("Experience"); st.json(r["experience_assessment"])
        st.subheader("Qualification"); st.json(r["qualification_assessment"])
    st.subheader("What drove the score"); st.table(r["factor_impacts"])
    st.caption(r["score_meaning"])
    with st.expander("Raw JSON output"):
        st.code(json.dumps(r, indent=2), language="json")

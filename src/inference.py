"""predict(resume, job_description) -> JSON-serialisable dict.

Design rules to "minimise misleading predictions":
  * absence of evidence is NOT reported as a confirmed mismatch (separate status fields);
  * low-information inputs get a reliability warning and can never be labelled "Suitable";
  * required skills outside the taxonomy are matched literally instead of being ignored.
"""
import os
import joblib
import numpy as np
import pandas as pd

from .data_gen import LABELS, T_PART, T_SUIT
from .features import FEATURE_GROUPS, FEATURES, _credit, build_matrix
from .parsing import parse_jd, parse_resume
from .taxonomy import RELATED

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "model.joblib")
_BUNDLE = None
EDU_NAMES = {0: "not specified", 1: "diploma", 2: "bachelor's", 3: "master's", 4: "PhD"}
SCORE_MEANING = ("0-100 estimate of how well the candidate covers the job's mandatory skills, experience and education "
                 "(roughly: <40 Unsuitable, 40-65 Partially Suitable, 66+ Suitable). It reflects evidence found in the "
                 "resume text, not a verified assessment; missing resume information lowers reliability, not just the score.")


def _bundle():
    global _BUNDLE
    if _BUNDLE is None:
        if not os.path.exists(MODEL_PATH):           # reproducible: auto-train if no artefact is shipped
            from .train import main
            main()
        _BUNDLE = joblib.load(MODEL_PATH)
    return _BUNDLE


def _band(score, label):
    lo, hi = {"Unsuitable": (0, T_PART - .1), "Partially Suitable": (T_PART, T_SUIT - .1), "Suitable": (T_SUIT, 100)}[label]
    return float(min(max(score, lo), hi))


def predict(resume, job_description):
    b = _bundle()
    resume, job_description = (resume or "").strip(), (job_description or "").strip()
    R, J = parse_resume(resume), parse_jd(job_description)
    warnings = []
    if len(job_description.split()) < 8 or not J["mandatory"]:
        warnings.append("No recognisable required skills were found in the job description; the result is not reliable.")
    if len(resume.split()) < 25:
        warnings.append("The resume is very short; the result is not reliable.")
    if not R["skills"]:
        warnings.append("No known skills were detected in the resume (parsing problem or an unfamiliar domain).")

    X = build_matrix([R], [J], b["textsim"])[FEATURES]
    proba = b["clf"].predict_proba(X)[0]
    k = int(np.argmax(proba)); label = LABELS[k]
    raw_score = float(np.clip(b["reg"].predict(X)[0], 0, 100))

    # ----- reliability (information completeness, not just model confidence)
    f = X.iloc[0]
    info = f["info_score"]
    if R["unknown_ratio"] > .4:
        warnings.append(f"{R['unknown_ratio']:.0%} of the resume's skill entries are unfamiliar terms that the model cannot evaluate.")
    if R["years"] is None and J["min_years"]:
        warnings.append("The resume does not state work experience, so the experience requirement could not be verified.")
    if R["edu"] is None and J["edu_req"]:
        warnings.append("The resume does not state education, so the education requirement could not be verified.")
    low = (not J["mandatory"]) or (not R["skills"]) or len(resume.split()) < 12 or info < .34
    level = "low" if low else ("medium" if (info < .67 or proba.max() < .5 or R["unknown_ratio"] > .4 or len(resume.split()) < 25) else "high")
    if level == "low" and label == "Suitable":
        label = "Partially Suitable"
        warnings.append("Downgraded from Suitable to Partially Suitable because the available information is insufficient to confirm a strong match.")
    # ----- skills
    tl = resume.lower(); have, learn = R["skills"], R["learning"]
    matched, related, missing, learning_hits = [], [], [], []
    for s in J["mandatory"]:
        c = _credit(s, have, learn, tl)
        if c >= 1.0: matched.append(s)
        elif s in learn: learning_hits.append(s)
        elif c >= .3:
            via = max(have, key=lambda h: RELATED.get(s, {}).get(h, 0))
            related.append({"required": s, "evidenced_by": via, "similarity": round(RELATED[s][via], 2)})
        else: missing.append(s)
    sparse = len(have) < 5
    missing_out = [{"skill": s,
                    "status": "not_found_in_resume",
                    "interpretation": ("resume lists few skills - may simply be omitted" if sparse
                                       else "resume lists other skills but not this one - likely a real gap")} for s in missing]
    missing_out += [{"skill": s, "status": "only_learning_or_coursework", "interpretation": "mentioned as learning/coursework, not as working experience"} for s in learning_hits]
    pref_hit = [s for s in J["preferred"] if _credit(s, have, learn, tl) >= 1.0]

    if level == "low":   # not enough evidence to claim a good match: cap, and say so
        if raw_score > 50: warnings.append("Score capped at 50 because the inputs contain too little information.")
        raw_score = min(raw_score, 50.0)
        if label == "Partially Suitable" and not matched and not related: label = "Unsuitable"; raw_score = min(raw_score, T_PART - .1)
    score = _band(raw_score, label)


    # ----- experience / qualification (explicit "unknown" vs "confirmed")
    ry, jy = R["years"], J["min_years"]
    if jy is None or jy == 0:
        exp = dict(status="no_requirement_stated" if jy is None else "entry_level_ok", candidate_years=ry, required_years=jy)
        exp["detail"] = "The job does not require prior experience." if jy is not None else "The job description does not state an experience requirement."
    elif ry is None:
        exp = dict(status="unknown_candidate_experience", candidate_years=None, required_years=jy,
                   detail=f"Job requires {jy:g}+ years; the resume does not state experience (missing information, not a confirmed gap).")
    elif ry >= jy:
        exp = dict(status="meets", candidate_years=round(ry, 1), required_years=jy, detail=f"{ry:.1f} years found vs {jy:g} required.")
    else:
        exp = dict(status="below_requirement_confirmed", candidate_years=round(ry, 1), required_years=jy,
                   detail=f"{ry:.1f} years found vs {jy:g} required (gap {jy - ry:.1f}).")
    re_, je = R["edu"], J["edu_req"]
    if je is None:
        qual = dict(status="no_requirement_stated", candidate=EDU_NAMES.get(re_, "not stated"), required="not specified", detail="No education requirement detected.")
    elif re_ is None:
        qual = dict(status="unknown_candidate_education", candidate="not stated", required=EDU_NAMES[je],
                    detail="Resume does not state education (missing information, not a confirmed mismatch).")
    elif re_ >= je:
        qual = dict(status="meets", candidate=EDU_NAMES[re_], required=EDU_NAMES[je], detail="Education level meets the requirement.")
    else:
        qual = dict(status="below_requirement_confirmed", candidate=EDU_NAMES[re_], required=EDU_NAMES[je],
                    detail=f"Resume shows {EDU_NAMES[re_]}; job asks for {EDU_NAMES[je]}.")

    # ----- model-based explanation: occlusion of each feature group (replace with training medians)
    base = b["reg"].predict(X)[0]; impacts = []
    for g, cols in FEATURE_GROUPS.items():
        Xm = X.copy()
        for c in cols: Xm[c] = b["medians"][c]
        impacts.append({"factor": g, "score_impact": round(float(base - b["reg"].predict(Xm)[0]), 1)})
    impacts.sort(key=lambda d: -abs(d["score_impact"]))
    parts = [f"Covers {len(matched)}/{len(J['mandatory'])} mandatory skills"
             + (f" (+{len(related)} via related skills)" if related else "") + "."]
    if missing: parts.append("Missing: " + ", ".join(missing[:5]) + ".")
    parts.append(exp["detail"]); parts.append(qual["detail"])
    parts.append(f"Model confidence {proba.max():.0%}; biggest drivers: " + ", ".join(f"{d['factor']} ({d['score_impact']:+.0f})" for d in impacts[:2]) + ".")

    return {
        "matching_score": round(score, 1), "suitability": label,
        "class_probabilities": {l: round(float(p), 3) for l, p in zip(LABELS, proba)},
        "matched_skills": matched, "matched_preferred_skills": pref_hit,
        "related_skill_matches": related, "missing_mandatory_requirements": missing_out,
        "experience_assessment": exp, "qualification_assessment": qual,
        "explanation": " ".join(parts), "factor_impacts": impacts,
        "reliability": {"level": level, "model_confidence": round(float(proba.max()), 3), "information_completeness": round(float(info), 2), "warnings": warnings},
        "unrecognised_resume_terms": R["unknown_terms"][:10], "score_meaning": SCORE_MEANING,
    }

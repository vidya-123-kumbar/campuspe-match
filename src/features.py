"""Pair-level feature engineering.

Two kinds of features:
  * structured (deterministic, no fitting -> cannot leak): skill coverage, soft coverage via the skill
    relatedness table, experience / education gaps, "known?" flags, parse-quality signals.
  * text similarity (TF-IDF cosine, LSA cosine): these ARE fitted, so `TextSim` must be fitted on the
    training fold only. train.py does this inside every CV fold to prevent leakage.
"""
import re
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from .taxonomy import ALL_SKILLS, RELATED, ROLES, role_vectors

_IDX = {s: i for i, s in enumerate(ALL_SKILLS)}
_ROLE_M = role_vectors()

FEATURE_GROUPS = {
    "skills": ["mand_n", "pref_n", "mand_exact", "mand_cov", "mand_soft_cov", "mand_missing_n", "mand_learning_n",
               "pref_cov", "pref_soft_cov", "skill_cos", "role_match", "n_res_skills", "mand_min_credit"],
    "experience": ["res_years", "res_years_known", "jd_years", "jd_years_known", "exp_ratio", "exp_gap"],
    "education": ["res_edu", "edu_known", "jd_edu", "jd_edu_known", "edu_gap"],
    "text": ["tfidf_cos", "lsa_cos"],
    "quality": ["unknown_ratio", "fuzzy_matches", "has_skill_section", "res_words", "jd_words", "info_score"],
}
FEATURES = [f for g in FEATURE_GROUPS.values() for f in g]


def _credit(skill, have, learning, text=""):
    if skill not in _IDX:   # unseen / out-of-taxonomy requirement -> literal word-boundary match in the resume text
        return 1.0 if re.search(r"(?<![\w])" + re.escape(skill) + r"(?![\w])", text) else 0.0
    if skill in have: return 1.0
    c = max([RELATED.get(skill, {}).get(h, 0.0) for h in have] + [0.0])   # base table (truth uses a perturbed one)
    return max(c, 0.3) if skill in learning else c


def _vec(skills):
    v = np.zeros(len(ALL_SKILLS))
    for s in skills:
        if s in _IDX: v[_IDX[s]] = 1
    return v


def pair_features(res, jd):
    have, learn = res["skills"], res["learning"]
    mand, pref = jd["mandatory"], jd["preferred"]
    tl = res["text"].lower()
    mc = [_credit(s, have, learn, tl) for s in mand]; pc = [_credit(s, have, learn, tl) for s in pref]
    exact = sum(c >= 1.0 for c in mc)
    rv, jv = _vec(have), _vec(list(mand) + list(pref))
    cos = float(rv @ jv / (np.linalg.norm(rv) * np.linalg.norm(jv))) if rv.any() and jv.any() else 0.0
    rr = _ROLE_M @ (rv / (np.linalg.norm(rv) or 1)); jr = _ROLE_M @ (jv / (np.linalg.norm(jv) or 1))
    ry, jy = res["years"], jd["min_years"]
    re_, je = res["edu"], jd["edu_req"]
    f = dict(
        mand_n=len(mand), pref_n=len(pref), mand_exact=exact,
        mand_cov=exact / len(mand) if mand else 0.0, mand_soft_cov=float(np.mean(mc)) if mc else 0.0,
        mand_missing_n=sum(c < 0.3 for c in mc), mand_learning_n=sum(s in learn for s in mand),
        pref_cov=(sum(c >= 1.0 for c in pc) / len(pc)) if pref else 0.5,
        pref_soft_cov=float(np.mean(pc)) if pc else 0.5, skill_cos=cos,
        role_match=float(rr @ jr / ((np.linalg.norm(rr) * np.linalg.norm(jr)) or 1)),
        n_res_skills=len(have), mand_min_credit=min(mc) if mc else 0.0,
        res_years=ry or 0.0, res_years_known=int(ry is not None), jd_years=jy or 0.0, jd_years_known=int(jy is not None),
        exp_ratio=min((ry or 0.0) / jy, 1.5) if jy else 1.5, exp_gap=max(0.0, (jy or 0.0) - (ry or 0.0)),
        res_edu=re_ or 0, edu_known=int(re_ is not None), jd_edu=je or 0, jd_edu_known=int(je is not None),
        edu_gap=max(0, (je or 0) - (re_ or 0)) if re_ is not None else 0,
        unknown_ratio=res["unknown_ratio"], fuzzy_matches=res["fuzzy_matches"],
        has_skill_section=int(res["has_skill_section"]), res_words=res["n_words"], jd_words=jd["n_words"],
        info_score=(int(bool(have)) + int(ry is not None) + int(re_ is not None)) / 3,
    )
    return f


class TextSim:
    """TF-IDF + LSA cosine between resume and JD. FIT ON TRAINING DATA ONLY."""
    def __init__(self, n_components=40):
        self.tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=3, sublinear_tf=True)
        self.svd = TruncatedSVD(n_components, random_state=0)

    def fit(self, resume_texts, jd_texts):
        X = self.tfidf.fit_transform(list(resume_texts) + list(jd_texts))
        self.svd.fit(X)
        return self

    def transform(self, resume_texts, jd_texts):
        A, B = self.tfidf.transform(resume_texts), self.tfidf.transform(jd_texts)
        tf = np.asarray(A.multiply(B).sum(axis=1)).ravel()          # rows are L2-normalised -> cosine
        a, b = self.svd.transform(A), self.svd.transform(B)
        den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        ls = np.where(den > 0, (a * b).sum(1) / np.where(den > 0, den, 1), 0.0)
        return tf, ls


def build_matrix(res_list, jd_list, textsim):
    rows = [pair_features(r, j) for r, j in zip(res_list, jd_list)]
    df = pd.DataFrame(rows)
    tf, ls = textsim.transform([r["text"] for r in res_list], [j["text"] for j in jd_list])
    df["tfidf_cos"], df["lsa_cos"] = tf, ls
    return df[FEATURES]

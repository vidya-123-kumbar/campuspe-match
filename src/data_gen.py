"""Synthetic resume / job-description pair generator.

WHY SYNTHETIC: no public dataset has (resume, JD, suitability) labels with a documented, licensable
ground truth, and CampusPe provides none. We therefore generate pairs from an explicit *latent* process:

  1. A hidden candidate (true skills, true years, true education) and a hidden job (mandatory /
     preferred skills, min years, education) are sampled.
  2. A latent suitability score is computed from the HIDDEN truth (incl. partial credit for related
     skills using a *perturbed* relatedness table, plus Gaussian label noise, plus two business rules:
     <30% mandatory coverage => at most 35; <70% coverage => never 'Suitable').
  3. Both are rendered into messy free text (several templates, aliases, typos, unknown tools,
     missing sections). The model only ever sees the text, never the hidden fields.

So errors come from (a) extraction mistakes, (b) information deliberately omitted from the text and
(c) label noise -- the same families of problems found in real data. Limitation: the labelling rule is
ours, so absolute scores say nothing about real recruiters' judgement (see README).
"""
import argparse
import hashlib
import json
from datetime import date

import numpy as np
import pandas as pd

from .taxonomy import ROLE_SKILLS, ROLES, ALIASES, RELATED

TITLES = {
    "data_scientist": ["Data Scientist", "Junior Data Scientist", "Applied Scientist"],
    "ml_engineer": ["Machine Learning Engineer", "ML Engineer", "AI Engineer"],
    "backend": ["Backend Developer", "Software Engineer - Backend", "Python/Java Developer"],
    "frontend": ["Frontend Developer", "UI Engineer", "React Developer"],
    "fullstack": ["Full Stack Developer", "Full-Stack Engineer", "Web Developer"],
    "devops": ["DevOps Engineer", "Site Reliability Engineer", "Cloud Engineer"],
    "data_analyst": ["Data Analyst", "Business Analyst", "BI Analyst"],
    "qa": ["QA Engineer", "Test Automation Engineer", "Software Tester"],
    "mobile": ["Mobile App Developer", "Android Developer", "iOS Developer"],
    "digital_marketing": ["Digital Marketing Executive", "SEO Specialist", "Growth Marketer"],
    "hr": ["HR Executive", "Talent Acquisition Specialist", "HR Generalist"],
    "finance": ["Accountant", "Finance Executive", "Financial Analyst"],
    "sales": ["Sales Executive", "Business Development Executive", "Account Manager"],
    "vlsi": ["VLSI Design Engineer", "ASIC CAD Engineer", "RTL Design Engineer"],
}
UNKNOWN_TOOLS = ["Quantix", "ZenFlow", "KrakenDB", "Lumio", "Nimbus Suite", "PyForge", "DataLoom", "Orbitron",
                 "Veltrix", "SparkLine Pro", "Cobalt CMS", "HyperGrid", "TaskNova", "Pixelwave", "Mercury ERP"]
COMPANIES = ["Acme Labs", "BlueOrbit", "Finexa", "Kiwi Systems", "Northwind", "Zephyr Tech", "Metro Soft", "Orchid Analytics"]
FILLER_JD = ["We are a fast-growing company building products for millions of users.",
             "You will work with a collaborative team in Bengaluru.",
             "This is a great opportunity to learn and grow.",
             "We value ownership, curiosity and clear communication."]
FILLER_RES = ["Passionate and hardworking professional.", "Quick learner with strong team spirit.",
              "Looking for a challenging role to grow my career."]
EDU_TEXT = {1: ["Diploma in Computer Engineering", "Diploma in Electronics"],
            2: ["B.Tech in Computer Science", "BCA", "B.E. in Information Science", "B.Sc. in Computer Science", "B.Com"],
            3: ["M.Tech in Computer Science", "MCA", "M.Sc. in Data Science", "MBA"], 4: ["PhD in Computer Science"]}
JD_EDU_TEXT = {2: ["Bachelor's degree in a relevant field required.", "B.E./B.Tech/BCA or equivalent degree."],
               3: ["Master's degree (MCA/M.Tech/MBA) required.", "Postgraduate degree in a relevant discipline."]}
MONTH_NAMES = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
TODAY = date(2026, 11, 28)

LABELS = ["Unsuitable", "Partially Suitable", "Suitable"]
T_SUIT, T_PART = 66, 40  # latent-score thresholds


def _disp(rng, skill, typo_p=0.0):
    names = [skill] + ALIASES.get(skill, [])
    s = names[rng.integers(len(names))] if rng.random() < 0.35 else skill
    s = s.upper() if (len(s) <= 4 and rng.random() < .4) else (s.title() if rng.random() < .4 else s)
    if typo_p and rng.random() < typo_p and len(s) >= 6:
        i = rng.integers(1, len(s) - 2); s = s[:i] + s[i + 1] + s[i] + s[i + 2:]
    return s


def _noisy_rel(a, b):
    base = RELATED.get(a, {}).get(b, 0.0)
    if base == 0: return 0.0
    h = int(hashlib.md5(f"{a}|{b}".encode()).hexdigest()[:6], 16) / 0xFFFFFF  # deterministic perturbation
    return float(np.clip(base + (h - .5) * .3, 0, 1))


def _credit(skill, possessed, learning):
    if skill in possessed: return 1.0
    c = max([_noisy_rel(skill, p) for p in possessed] + [0.0])
    if skill in learning: c = max(c, 0.3)
    return c


def latent_score(rng, jd, cand):
    m = np.mean([_credit(s, cand["skills"], cand["learning"]) for s in jd["mandatory"]])
    p = np.mean([_credit(s, cand["skills"], cand["learning"]) for s in jd["preferred"]]) if jd["preferred"] else .5
    ry = jd["min_years"] or 0
    ex = min(cand["years"] / ry, 1.0) if ry > 0 else 1.0
    er = jd["edu_req"] or 0
    ed = 1.0 if cand["edu"] >= er else (0.5 if cand["edu"] == er - 1 else 0.2)
    sc = 100 * (.55 * m + .12 * p + .23 * ex + .10 * ed)
    if m < .3: sc = min(sc, 35)
    sc = sc + rng.normal(0, 4)
    if m < .7: sc = min(sc, T_SUIT - .1)   # business rule: missing too many mandatory skills can never be 'Suitable'
    return float(np.clip(sc, 0, 100)), dict(m=m, p=p, ex=ex, ed=ed)


# ----------------------------------------------------------------------------------- job descriptions
def gen_jd(rng, role, shift=False):
    pool = ROLE_SKILLS[role]
    n_m = int(rng.integers(3, 7)); n_p = int(rng.integers(0, 4))
    order = list(rng.permutation(pool))
    mand = order[:n_m]; pref = order[n_m:n_m + n_p]
    if shift and rng.random() < .35:   # an unseen (out-of-taxonomy) mandatory tool
        mand[0] = str(rng.choice(UNKNOWN_TOOLS))
    min_years = int(rng.choice([0, 0, 1, 2, 3, 4, 5, 6]))
    edu_req = rng.choice([0, 2, 2, 3], p=[.25, .4, .15, .2]); edu_req = int(edu_req) or None
    title = TITLES[role][rng.integers(3)]
    style = rng.choice(["A", "B", "C", "D"] if shift else ["A", "B", "C"])
    d = lambda s: _disp(rng, s)
    exp_line = (f"{min_years}+ years of experience" if min_years > 1 else
                f"{min_years}-1 years of experience" if min_years == 0 and rng.random() < .5 else
                f"Minimum {min_years} year of relevant experience" if min_years == 1 else "Freshers are welcome")
    if min_years == 0 and rng.random() < .3: exp_line = None
    edu_line = JD_EDU_TEXT[edu_req][rng.integers(2)] if edu_req else None
    fill = " ".join(rng.permutation(FILLER_JD)[:2])
    if style == "A":
        t = [f"Job Title: {title}", fill, "", "Requirements:"] + [f"- {d(s)}" for s in mand]
        if exp_line: t.append(f"- {exp_line}")
        if edu_line: t.append(f"- {edu_line}")
        if pref: t += ["", "Nice to have:"] + [f"- {d(s)}" for s in pref]
    elif style == "B":
        t = [f"We are hiring a {title}. {fill}",
             f"The ideal candidate is proficient in {', '.join(d(s) for s in mand[:-1])} and {d(mand[-1])}"
             if len(mand) > 1 else f"The ideal candidate is proficient in {d(mand[0])}",
             (exp_line + ".") if exp_line else "", edu_line or ""]
        if pref: t.append(f"Knowledge of {' and '.join(d(s) for s in pref)} is a plus.")
    elif style == "C":
        t = [f"{title}", f"Must have: {', '.join(d(s) for s in mand)}", exp_line or "", edu_line or ""]
        if pref: t.append(f"Good to have: {', '.join(d(s) for s in pref)}")
        t.append(fill)
    else:  # style D: terse "stack" format, only used for the shifted/OOD test set
        t = [f"Role: {title} | Stack: {' / '.join(d(s) for s in mand)}",
             f"Exp: {min_years} yrs" if exp_line else "", f"Bonus: {', '.join(d(s) for s in pref)}" if pref else "",
             f"Edu: {edu_line}" if edu_line else ""]
    return dict(text="\n".join(x for x in t if x is not None), role=role, mandatory=mand, preferred=pref,
                min_years=min_years if exp_line or min_years else 0, edu_req=edu_req, style=style)


# ----------------------------------------------------------------------------------------- resumes
def _dates_for(rng, years):
    total = max(1, int(round(years * 12))); k = int(rng.integers(1, 4)) if total > 12 else 1
    cuts = sorted(rng.choice(np.arange(1, total), size=k - 1, replace=False)) if k > 1 and total > k else []
    durs = np.diff([0] + list(cuts) + [total]).tolist()
    end_gap = 0 if rng.random() < .6 else int(rng.integers(1, 8))
    y, m = TODAY.year, TODAY.month - end_gap
    while m < 1: m += 12; y -= 1
    out = []
    for i, dur in enumerate(durs):  # most recent job first
        sy, sm = y, m - dur + 1
        while sm < 1: sm += 12; sy -= 1
        end = "Present" if (i == 0 and end_gap == 0) else f"{MONTH_NAMES[m - 1]} {y}"
        out.append(f"{MONTH_NAMES[sm - 1]} {sy} - {end}")
        m, y = sm - 1, sy
        if m < 1: m += 12; y -= 1
    return out


def gen_resume(rng, jd, shift=False):
    role = jd["role"] if rng.random() < .55 else str(rng.choice(ROLES))
    pool = ROLE_SKILLS[role]
    f = rng.uniform(.25, 1.0)
    k = max(2, int(round(f * len(pool))))
    sk = set(rng.permutation(pool)[:k].tolist())
    if rng.random() < .25: sk |= set(rng.permutation(ROLE_SKILLS[str(rng.choice(ROLES))])[:2].tolist())
    learning = {s for s in jd["mandatory"] if s not in sk and rng.random() < .25}
    years = 0.0 if rng.random() < .35 else float(np.clip(rng.gamma(2, 1.8) + .5, .5, 12))
    edu = int(rng.choice([1, 2, 3, 4], p=[.07, .6, .3, .03]))
    style = rng.choice(["A", "B", "C"], p=[.55, .3, .15])
    typo_p = .10 if shift else .03
    n_unk = int(rng.integers(2, 6) if shift else rng.integers(0, 4))
    unknown = list(rng.permutation(UNKNOWN_TOOLS)[:n_unk])
    extras = [u for u in jd["mandatory"] if u in UNKNOWN_TOOLS and rng.random() < .5]
    sk |= set(extras); unknown = [u for u in unknown if u not in extras]
    skl = list(rng.permutation(sorted(sk)))
    if style == "C": skl = skl[:3]; unknown = unknown[:1]
    name = f"{rng.choice(['Aarav','Diya','Rohan','Meera','Kiran','Sana','Vikram','Anita'])} {rng.choice(['Sharma','Rao','Nair','Das','Khan','Patil'])}"
    lines = [name, "Summary", " ".join(rng.permutation(FILLER_RES)[:rng.integers(1, 3)])]
    yr_mode = rng.choice(["ranges", "stated", "omit"], p=[.5, .4, .1])
    exp_block = []
    if years == 0:
        if yr_mode != "omit": exp_block = ["Experience", "Fresher - no prior work experience"]
    elif yr_mode == "ranges":
        exp_block = ["Experience"] + [f"{r}  {rng.choice(COMPANIES)}" for r in _dates_for(rng, years)]
    elif yr_mode == "stated":
        lines[2] += f" {years:.0f} years of experience in the industry." if years >= 1 else f" {int(years*12)} months of experience."
    bullets = []
    if style in ("B", "C") or rng.random() < .5:
        for s in skl[:3]:
            bullets.append(f"- Built a {rng.choice(['dashboard','service','pipeline','tool','module'])} using {_disp(rng, s)}.")
    if style == "B":
        exp_block = exp_block[:1] + bullets + exp_block[1:] if exp_block else ["Experience"] + bullets
        bullets = []
    lines += exp_block
    if style != "B":
        lines += ["Skills: " + ", ".join(_disp(rng, s, typo_p) for s in skl + unknown)]
    ed = None if rng.random() < .08 else EDU_TEXT[edu][rng.integers(len(EDU_TEXT[edu]))]
    if ed:
        y1 = TODAY.year - int(rng.integers(1, 12)); lines += ["Education", f"{ed}, {rng.choice(COMPANIES)} Institute, {y1 - 4} - {y1}"]
    if bullets: lines += ["Projects"] + bullets
    if learning: lines += ["Currently learning: " + ", ".join(_disp(rng, s) for s in learning)]
    if rng.random() < .5: lines += ["Interests: reading, chess, cricket"]
    return dict(text="\n".join(lines), skills=sk, learning=learning, years=years, edu=edu, role=role, style=style)


def generate(n_jds=420, per_jd=14, seed=42, shift=False):
    rng = np.random.default_rng(seed); rows = []
    for j in range(n_jds):
        role = ROLES[j % len(ROLES)] if not shift else str(rng.choice(ROLES))
        jd = gen_jd(rng, role, shift)
        for _ in range(per_jd):
            c = gen_resume(rng, jd, shift)
            sc, parts = latent_score(rng, jd, c)
            rows.append(dict(
                jd_id=f"{'S' if shift else 'J'}{j:04d}", role_jd=role, role_resume=c["role"], resume_text=c["text"],
                jd_text=jd["text"], score=round(sc, 1),
                label=LABELS[0] if sc < T_PART else LABELS[1] if sc < T_SUIT else LABELS[2],
                jd_style=jd["style"], res_style=c["style"],
                meta=json.dumps(dict(true_skills=sorted(c["skills"]), true_years=round(c["years"], 2), true_edu=c["edu"],
                                     mandatory=jd["mandatory"], preferred=jd["preferred"], min_years=jd["min_years"],
                                     edu_req=jd["edu_req"], parts={k: round(float(v), 3) for k, v in parts.items()}))))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="data"); a = ap.parse_args()
    main = generate(seed=42); main.to_csv(f"{a.out}/pairs.csv", index=False)
    ood = generate(n_jds=140, per_jd=14, seed=777, shift=True); ood.to_csv(f"{a.out}/shifted_test.csv", index=False)
    print(main.label.value_counts(normalize=True).round(3).to_dict(), len(main), len(ood))
    print(ood.label.value_counts(normalize=True).round(3).to_dict())

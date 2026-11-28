"""Error analysis on held-out test pairs:  python -m src.error_analysis  -> results/error_analysis.md"""
import json
import numpy as np, pandas as pd
from sklearn.metrics import f1_score

from .data_gen import LABELS, T_PART, T_SUIT
from .parsing import parse_jd, parse_resume


def cause(row, R, J, m):
    """Heuristic root-cause attribution using the hidden generator truth (only possible because data is synthetic)."""
    causes = []
    s = row.score
    if min(abs(s - T_PART), abs(s - T_SUIT)) <= 5: causes.append("near decision boundary / label noise")
    true_sk = set(m["true_skills"]); mand = [x.lower() for x in m["mandatory"]]
    if any(x in true_sk and x not in R["skills"] and x not in R["text"].lower() for x in mand):
        causes.append("extraction miss: candidate truly has a required skill that the resume text does not show")
    if (R["years"] is None and m["true_years"] > 0 and (m["min_years"] or 0) > 0) or (R["edu"] is None and m["edu_req"]):
        causes.append("missing information: experience/education not stated in resume")
    if R["unknown_ratio"] > .3: causes.append("many unfamiliar terms in resume")
    return causes or ["unexplained by rules -> model error"]


def snippet(t, n=420):
    t = t.replace("\n", " | ")
    return t if len(t) <= n else t[:n] + " ..."


def main():
    d = pd.read_csv("results/test_predictions.csv")
    d["y"] = d.label.map({l: i for i, l in enumerate(LABELS)})
    wrong = d[d.pred != d.y].copy()
    out = [f"# Error analysis (held-out test, {len(d)} pairs, {len(wrong)} wrong = {len(wrong) / len(d):.1%})\n"]
    # slices
    def slice_tbl(col):
        rows = []
        for k, g in d.groupby(col):
            rows.append(dict(**{col: k}, n=len(g), accuracy=round((g.pred == g.y).mean(), 3), macro_f1=round(f1_score(g.y, g.pred, average="macro"), 3)))
        return pd.DataFrame(rows).sort_values("macro_f1")
    for col, title in [("role_jd", "job category"), ("res_style", "resume layout"), ("jd_style", "JD layout")]:
        out += [f"## Performance by {title}\n", slice_tbl(col).to_markdown(index=False), ""]
    # confusion pairs
    pairs = wrong.groupby(["label", "pred"]).size().rename("count").reset_index()
    pairs["pred"] = pairs.pred.map(dict(enumerate(LABELS)))
    out += ["## Which mistakes occur\n", pairs.rename(columns={"label": "true", "pred": "predicted"}).to_markdown(index=False), ""]
    crit = wrong[(wrong.label == "Suitable") & (wrong.pred == 0) | (wrong.label == "Unsuitable") & (wrong.pred == 2)]
    out.append(f"Critical errors (Suitable<->Unsuitable): **{len(crit)}** ({len(crit) / len(d):.2%}); boundary errors (adjacent classes) dominate.\n")

    # attribute causes to every wrong prediction
    wc = []
    for _, r in wrong.iterrows():
        R, J, m = parse_resume(r.resume_text), parse_jd(r.jd_text), json.loads(r.meta)
        wc.append(cause(r, R, J, m))
    wrong["causes"] = wc
    flat = pd.Series([c for cs in wc for c in cs]).value_counts()
    out += ["## Root-cause attribution (a wrong prediction can have several causes)\n", pd.DataFrame({"cause": flat.index, "wrong_predictions": flat.values, "share_of_errors": (flat.values / len(wrong)).round(3)}).to_markdown(index=False), ""]
    # confidence calibration of errors
    out.append(f"Mean confidence on correct predictions {d[d.pred == d.y].conf.mean():.2f} vs wrong {wrong.conf.mean():.2f}; "
               f"{(wrong.conf > .9).sum()} wrong predictions had confidence > 0.9 (over-confident).\n")

    # case studies
    cases = pd.concat([wrong.sort_values("conf", ascending=False).head(3), crit.head(2), wrong.sample(min(3, len(wrong)), random_state=1)]).drop_duplicates("resume_text").head(7)
    out.append("## Case studies\n")
    for n, (_, r) in enumerate(cases.iterrows(), 1):
        R, J, m = parse_resume(r.resume_text), parse_jd(r.jd_text), json.loads(r.meta)
        out += [f"### Case {n}: true **{r.label}** (score {r.score}), predicted **{LABELS[int(r.pred)]}** (confidence {r.conf:.2f})",
                f"- JD mandatory (truth): {m['mandatory']}  | parsed: {J['mandatory']}  | min years truth/parsed: {m['min_years']}/{J['min_years']}",
                f"- Resume true skills: {m['true_skills']}",
                f"- Resume parsed skills: {sorted(R['skills'])} | learning: {sorted(R['learning'])}",
                f"- Years true/parsed: {m['true_years']}/{R['years']} | education true/parsed: {m['true_edu']}/{R['edu']} (JD requires {m['edu_req']}/{J['edu_req']})",
                f"- Latent components: {m['parts']}",
                f"- Likely cause: **{'; '.join(cause(r, R, J, m))}**",
                f"- Resume excerpt: `{snippet(r.resume_text)}`", ""]
    open("results/error_analysis.md", "w").write("\n".join(out)); print("\n".join(out[:60]))


if __name__ == "__main__":
    main()

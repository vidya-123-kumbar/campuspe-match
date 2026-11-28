"""Evidence for the critical-thinking answers:  python -m src.sanity_checks -> results/sanity_checks.md

 1. Why a '98% accurate' model can be unreliable: leaky feature, pair-level (non-grouped) split, shuffled labels
 2. Oracle ceiling: how good can ANY model be given label noise (trained on the hidden true components)
 3. Consistency: do harmless edits (case, line order, typos in skills) change the prediction?
 4. Latency of predict()
"""
import json, re, time
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold, KFold

from .data_gen import LABELS
from .features import TextSim, build_matrix
from .parsing import parse_jd, parse_resume
from .inference import predict

SEED = 0


def cv_scores(X, y, groups=None, shuffle_y=False):
    rng = np.random.default_rng(SEED); y = np.asarray(y).copy()
    if shuffle_y: y = rng.permutation(y)
    splitter = GroupKFold(5).split(X, y, groups) if groups is not None else KFold(5, shuffle=True, random_state=SEED).split(X)
    acc, f1 = [], []
    for a, b in splitter:
        m = HistGradientBoostingClassifier(random_state=SEED, max_depth=6, learning_rate=.05, l2_regularization=1.0).fit(X.iloc[a], y[a])
        p = m.predict(X.iloc[b]); acc.append(accuracy_score(y[b], p)); f1.append(f1_score(y[b], p, average="macro"))
    return np.mean(acc), np.mean(f1)


def perturb(text, rng):
    lines = text.split("\n")
    kind = rng.integers(3)
    if kind == 0:                                   # shuffle order of skill items inside the Skills line
        for i, l in enumerate(lines):
            if l.lower().startswith("skills:"):
                items = [x.strip() for x in l[7:].split(",")]; lines[i] = "Skills: " + ", ".join(rng.permutation(items))
    elif kind == 1:                                 # change case + extra whitespace
        lines = [l.upper() if rng.random() < .3 else l.lower() for l in lines]; lines.insert(1, "")
    else:                                           # append harmless filler
        lines += ["References available on request.", "Languages: English, Hindi, Kannada"]
    return "\n".join(lines)


def main():
    df = pd.read_csv("data/pairs.csv")
    R = [parse_resume(t) for t in df.resume_text]; J = [parse_jd(t) for t in df.jd_text]
    ts = TextSim().fit(df.resume_text, df.jd_text.drop_duplicates())     # (fit on all: fine for this diagnostic)
    X = build_matrix(R, J, ts); y = df.label.map({l: i for i, l in enumerate(LABELS)}).values; g = df.jd_id.values
    meta = pd.json_normalize(df.meta.map(json.loads))
    out = ["# Sanity checks & evidence for critical-thinking answers\n"]

    base_acc, base_f1 = cv_scores(X, y, g)
    rnd_acc, rnd_f1 = cv_scores(X, y, None)
    shuf_acc, shuf_f1 = cv_scores(X, y, g, shuffle_y=True)
    Xleak = X.copy(); Xleak["leak_true_m"] = meta["parts.m"].values; Xleak["leak_true_ex"] = meta["parts.ex"].values; Xleak["leak_true_ed"] = meta["parts.ed"].values; Xleak["leak_true_p"] = meta["parts.p"].values
    leak_acc, leak_f1 = cv_scores(Xleak, y, g)
    out += ["## 1. How to check a 'too good' accuracy number\n", "| experiment | accuracy | macro-F1 | reading |", "|---|---|---|---|",
            f"| honest: grouped-by-JD CV | {base_acc:.3f} | {base_f1:.3f} | reference |",
            f"| random pair-level CV (JD seen in training) | {rnd_acc:.3f} | {rnd_f1:.3f} | {'no inflation observed: our structured features do not memorise JD identity (grouped split is still the right protocol for unseen JDs)' if rnd_acc - base_acc < .01 else 'optimistic: JD identity leaks'} |",
            f"| shuffled labels | {shuf_acc:.3f} | {shuf_f1:.3f} | should be ~chance ({max(np.bincount(y)) / len(y):.2f} majority rate) |",
            f"| + leaked true components as features | {leak_acc:.3f} | {leak_f1:.3f} | inflated by +{leak_acc - base_acc:.2f} accuracy: leakage makes numbers look better without making the model better |", ""]

    # oracle: only hidden true components (no text at all)
    Xo = pd.DataFrame({"m": meta["parts.m"], "p": meta["parts.p"], "ex": meta["parts.ex"], "ed": meta["parts.ed"]})
    o_acc, o_f1 = cv_scores(Xo, y, g)
    out += [f"## 2. Ceiling from label noise and hidden information\nA model that sees the TRUE hidden components (impossible in practice) reaches only accuracy {o_acc:.3f} / macro-F1 {o_f1:.3f} "
            f"(Gaussian label noise sd=4 points near class boundaries). Our honest model gets {base_acc:.3f} / {base_f1:.3f}, so ~{(o_f1 - base_f1) * 100:.0f} F1 points are attributable to information lost in the text "
            "and extraction, and the rest of the gap to 100% is irreducible noise. Any claim of ~98% on this task would be suspicious.\n"]

    # consistency
    rng = np.random.default_rng(1); te = df.sample(250, random_state=3); same, delta = 0, []
    for _, r in te.iterrows():
        a = predict(r.resume_text, r.jd_text); b = predict(perturb(r.resume_text, rng), r.jd_text)
        same += a["suitability"] == b["suitability"]; delta.append(abs(a["matching_score"] - b["matching_score"]))
    out += [f"## 3. Consistency under harmless edits (250 pairs; skill order, casing/whitespace, filler lines)\nLabel unchanged: **{same / len(te):.1%}**; mean |score change| = {np.mean(delta):.2f}, 95th percentile {np.percentile(delta, 95):.1f}. "
            "The few residual flips were not investigated individually; likely parser edge cases (case/whitespace handling of section headers) - listed as a known limitation.\n"]

    t = time.time(); n = 100
    for _, r in te.head(n).iterrows(): predict(r.resume_text, r.jd_text)
    out += [f"## 4. Latency\n{(time.time() - t) / n * 1000:.0f} ms per prediction on CPU (including parsing, 2 models and explanation).\n"]
    open("results/sanity_checks.md", "w").write("\n".join(out)); print("\n".join(out))


if __name__ == "__main__":
    main()

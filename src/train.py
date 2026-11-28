"""Full experiment pipeline:  python -m src.train

1. load / generate data, parse once (deterministic extraction -> no leakage)
2. split BY JOB DESCRIPTION (GroupShuffleSplit) so test JDs are unseen; CV is GroupKFold on jd_id
3. baseline + 3 model families, small grid search, TF-IDF/LSA refitted inside every fold
4. held-out test, shifted (OOD) test, leave-one-role-out, ablations, learning curve
5. save results/*.json|csv|md, figures, and models/model.joblib (final fit on all main data)
"""
import json, os, time, warnings
import numpy as np, pandas as pd, joblib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (cohen_kappa_score, confusion_matrix, f1_score, mean_absolute_error,
                             precision_recall_fscore_support)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, ParameterGrid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data_gen import LABELS, generate, T_PART, T_SUIT
from .features import FEATURES, FEATURE_GROUPS, TextSim, build_matrix
from .parsing import parse_jd, parse_resume

warnings.filterwarnings("ignore")
SEED = 42
L2I = {l: i for i, l in enumerate(LABELS)}
os.makedirs("results/figures", exist_ok=True); os.makedirs("models", exist_ok=True)
LOG = []  # experiment log rows


def load(path, seed, **kw):
    if not os.path.exists(path):
        generate(seed=seed, **kw).to_csv(path, index=False)
    df = pd.read_csv(path)
    df["R"] = [parse_resume(t) for t in df.resume_text]
    jd_cache = {}
    df["J"] = [jd_cache.setdefault(t, parse_jd(t)) for t in df.jd_text]
    df["y"] = df.label.map(L2I)
    return df


def matrix(df, ts):
    return build_matrix(list(df.R), list(df.J), ts)


def fit_ts(df):
    return TextSim().fit([r["text"] for r in df.R], [j["text"] for j in df.drop_duplicates("jd_id").J])


# ------------------------------------------------------------------------------------------ models
def make_model(name, **p):
    if name == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, **p))
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1, **p)
    if name == "hist_gb":
        return HistGradientBoostingClassifier(random_state=SEED, **p)
    raise ValueError(name)


GRIDS = {
    "logreg": {"C": [0.1, 1, 10]},
    "random_forest": {"max_depth": [6, 12, None], "min_samples_leaf": [1, 5]},
    "hist_gb": {"learning_rate": [0.05, 0.1], "max_depth": [3, 6], "l2_regularization": [0.0, 1.0]},
}


class Baseline:
    """Text-only baseline: cosine(resume, JD) thresholded. Thresholds chosen on the training fold."""
    def fit(self, X, y):
        c = X["tfidf_cos"].values; best = (-1, None)
        for a in np.quantile(c, np.linspace(.1, .6, 11)):
            for b in np.quantile(c, np.linspace(.4, .95, 12)):
                if b <= a: continue
                s = f1_score(y, np.digitize(c, [a, b]), average="macro")
                if s > best[0]: best = (s, (a, b))
        self.t = best[1]; return self
    def predict(self, X): return np.digitize(X["tfidf_cos"].values, self.t)
    def predict_proba(self, X):
        p = np.eye(3)[self.predict(X)]; return p * .8 + .1


def ece(proba, y, bins=10):
    conf, pred = proba.max(1), proba.argmax(1); acc = (pred == y).astype(float); e = 0
    for lo in np.linspace(0, 1, bins, endpoint=False):
        m = (conf > lo) & (conf <= lo + 1 / bins)
        if m.any(): e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def metrics(y, pred, proba=None):
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=[0, 1, 2], zero_division=0)
    cm = confusion_matrix(y, pred, labels=[0, 1, 2])
    out = dict(accuracy=float((y == pred).mean()), macro_f1=float(f1_score(y, pred, average="macro")),
               qwk=float(cohen_kappa_score(y, pred, weights="quadratic")),
               critical_error_rate=float(((y == 0) & (pred == 2)).sum() + ((y == 2) & (pred == 0)).sum()) / len(y),
               per_class={LABELS[i]: dict(precision=float(p[i]), recall=float(r[i]), f1=float(f[i])) for i in range(3)},
               confusion=cm.tolist())
    if proba is not None: out["ece"] = ece(proba, np.asarray(y))
    return out


def log(stage, name, params, **m):
    LOG.append(dict(stage=stage, model=name, params=json.dumps(params), **{k: round(v, 4) for k, v in m.items() if isinstance(v, float)}))


# ---------------------------------------------------------------------------------------------- main
def main():
    t0 = time.time()
    df = load("data/pairs.csv", 42)
    ood = load("data/shifted_test.csv", 777, n_jds=140, shift=True)
    gss = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=SEED)
    tr_i, te_i = next(gss.split(df, groups=df.jd_id))
    tr, te = df.iloc[tr_i].reset_index(drop=True), df.iloc[te_i].reset_index(drop=True)
    print(f"train {len(tr)} ({tr.jd_id.nunique()} JDs)  test {len(te)} ({te.jd_id.nunique()} JDs)  OOD {len(ood)}")

    # ---- 5-fold GroupKFold CV, text-sim refit per fold (leakage-safe)
    folds = []
    for a, b in GroupKFold(5).split(tr, groups=tr.jd_id):
        A, B = tr.iloc[a], tr.iloc[b]; ts = fit_ts(A)
        folds.append((matrix(A, ts), A.y.values, matrix(B, ts), B.y.values))
    results = {}
    def cv(name, params):
        f1s, trf1s = [], []
        for Xa, ya, Xb, yb in folds:
            m = Baseline() if name == "baseline" else make_model(name, **params)
            m.fit(Xa, ya); f1s.append(f1_score(yb, m.predict(Xb), average="macro")); trf1s.append(f1_score(ya, m.predict(Xa), average="macro"))
        return float(np.mean(f1s)), float(np.std(f1s)), float(np.mean(trf1s))
    s = cv("baseline", {}); results["baseline"] = ({}, *s); log("cv", "baseline", {}, cv_macro_f1=s[0], cv_std=s[1], train_macro_f1=s[2])
    for name, grid in GRIDS.items():
        best = None
        for p in ParameterGrid(grid):
            s = cv(name, p); log("cv", name, p, cv_macro_f1=s[0], cv_std=s[1], train_macro_f1=s[2])
            if best is None or s[0] > best[1]: best = (p, *s)
        results[name] = best
        print(f"{name:14s} best CV macro-F1 {best[1]:.3f} ± {best[2]:.3f} (train {best[3]:.3f}) {best[0]}")
    print(f"baseline       CV macro-F1 {results['baseline'][1]:.3f}")

    # ---- final fit on train, evaluate on held-out JDs and OOD set
    ts = fit_ts(tr); Xtr, Xte, Xood = matrix(tr, ts), matrix(te, ts), matrix(ood, ts)
    final = {}
    for name, (p, *_rest) in results.items():
        m = Baseline() if name == "baseline" else make_model(name, **p)
        m.fit(Xtr, tr.y.values)
        final[name] = {}
        for tag, X, d in [("test", Xte, te), ("ood", Xood, ood)]:
            pr = m.predict_proba(X); mm = metrics(d.y.values, pr.argmax(1), pr); final[name][tag] = mm
            log(tag, name, p, **{k: v for k, v in mm.items() if isinstance(v, float)})
    best_name = max((n for n in GRIDS), key=lambda n: results[n][1])
    print("selected:", best_name, "| test macro-F1", round(final[best_name]["test"]["macro_f1"], 3),
          "| OOD macro-F1", round(final[best_name]["ood"]["macro_f1"], 3))

    # ---- leave-one-role-out (unseen job category) for baseline and selected model
    loro = {}
    for role in sorted(df.role_jd.unique()):
        A, B = df[df.role_jd != role], df[df.role_jd == role]; ts_r = fit_ts(A); Xa, Xb = matrix(A, ts_r), matrix(B, ts_r)
        m = make_model(best_name, **results[best_name][0]).fit(Xa, A.y.values)
        b = Baseline().fit(Xa, A.y.values)
        loro[role] = dict(model_f1=float(f1_score(B.y, m.predict(Xb), average="macro")),
                          baseline_f1=float(f1_score(B.y, b.predict(Xb), average="macro")), n=len(B))
        log("leave_one_role_out", best_name, {"held_out": role}, macro_f1=loro[role]["model_f1"], baseline_macro_f1=loro[role]["baseline_f1"])
    print("leave-one-role-out mean F1:", round(np.mean([v["model_f1"] for v in loro.values()]), 3))

    # ---- ablation (retrain without each feature group, evaluate on test and OOD)
    abl = {}
    for g, cols in FEATURE_GROUPS.items():
        keep = [c for c in FEATURES if c not in cols]
        m = make_model(best_name, **results[best_name][0]).fit(Xtr[keep], tr.y.values)
        abl[g] = dict(test_f1=float(f1_score(te.y, m.predict(Xte[keep]), average="macro")),
                      ood_f1=float(f1_score(ood.y, m.predict(Xood[keep]), average="macro")))
        log("ablation", best_name, {"dropped": g}, test_macro_f1=abl[g]["test_f1"], ood_macro_f1=abl[g]["ood_f1"])
    only_text = make_model(best_name, **results[best_name][0]).fit(Xtr[FEATURE_GROUPS["text"]], tr.y.values)
    abl["ONLY_text_features"] = dict(test_f1=float(f1_score(te.y, only_text.predict(Xte[FEATURE_GROUPS["text"]]), average="macro")),
                                     ood_f1=float(f1_score(ood.y, only_text.predict(Xood[FEATURE_GROUPS["text"]]), average="macro")))

    # ---- learning curve (over-/under-fitting check)
    jds = tr.jd_id.unique(); rng = np.random.default_rng(0); lc = []
    for frac in [.1, .2, .4, .7, 1.0]:
        sel = set(rng.permutation(jds)[:max(5, int(frac * len(jds)))]); sub = tr[tr.jd_id.isin(sel)]
        ts_s = fit_ts(sub); Xs = matrix(sub, ts_s); Xt = matrix(te, ts_s)
        m = make_model(best_name, **results[best_name][0]).fit(Xs, sub.y.values)
        lc.append((len(sub), f1_score(sub.y, m.predict(Xs), average="macro"), f1_score(te.y, m.predict(Xt), average="macro")))

    # ---- score regressor (0-100) trained on latent score; MAE on test
    reg = HistGradientBoostingRegressor(random_state=SEED, max_depth=4, learning_rate=.05).fit(Xtr, tr.score.values)
    pred_sc = np.clip(reg.predict(Xte), 0, 100)
    sc_metrics = dict(mae=float(mean_absolute_error(te.score, pred_sc)), spearman=float(pd.Series(pred_sc).corr(te.score.reset_index(drop=True), method="spearman")),
                      ood_mae=float(mean_absolute_error(ood.score, np.clip(reg.predict(Xood), 0, 100))))
    print("score regressor:", {k: round(v, 3) for k, v in sc_metrics.items()})

    # ---- persist results
    best_model = make_model(best_name, **results[best_name][0]).fit(Xtr, tr.y.values)
    json.dump(dict(selected=best_name, params=results[best_name][0],
                   cv={n: dict(params=r[0], macro_f1=r[1], std=r[2], train_macro_f1=r[3]) for n, r in results.items()},
                   final=final, leave_one_role_out=loro, ablation=abl, learning_curve=lc, score_regressor=sc_metrics,
                   split=dict(train=len(tr), test=len(te), ood=len(ood))), open("results/metrics.json", "w"), indent=1)
    pd.DataFrame(LOG).to_csv("results/experiments.csv", index=False)
    figures(final, results, best_name, loro, lc, abl)
    # per-pair test predictions for error analysis
    P = best_model.predict_proba(Xte)
    out = te.drop(columns=["R", "J"]).copy(); out["pred"] = P.argmax(1); out["conf"] = P.max(1); out["pred_score"] = pred_sc
    for i, l in enumerate(LABELS): out["p_" + l] = P[:, i]
    out.to_csv("results/test_predictions.csv", index=False)
    Po = best_model.predict_proba(Xood)
    o2 = ood.drop(columns=["R", "J"]).copy(); o2["pred"] = Po.argmax(1); o2["conf"] = Po.max(1)
    o2.to_csv("results/ood_predictions.csv", index=False)
    Xte.assign(y=te.y.values).to_csv("results/test_features.csv", index=False)

    # ---- final artefact: refit everything on ALL main data
    ts_all = fit_ts(df); Xall = matrix(df, ts_all)
    clf = make_model(best_name, **results[best_name][0]).fit(Xall, df.y.values)
    reg_all = HistGradientBoostingRegressor(random_state=SEED, max_depth=4, learning_rate=.05).fit(Xall, df.score.values)
    joblib.dump(dict(textsim=ts_all, clf=clf, reg=reg_all, medians=Xall.median().to_dict(), features=FEATURES,
                     model_name=best_name, params=results[best_name][0]), "models/model.joblib", compress=3)
    print(f"done in {time.time() - t0:.0f}s")


def figures(final, results, best, loro, lc, abl):
    names = ["baseline"] + list(GRIDS)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    x = np.arange(len(names)); w = .38
    ax[0].bar(x - w / 2, [final[n]["test"]["macro_f1"] for n in names], w, label="held-out JDs")
    ax[0].bar(x + w / 2, [final[n]["ood"]["macro_f1"] for n in names], w, label="shifted/OOD set")
    ax[0].set_xticks(x); ax[0].set_xticklabels(names, rotation=15); ax[0].set_ylabel("macro-F1"); ax[0].legend(); ax[0].set_title("Model comparison")
    cm = np.array(final[best]["test"]["confusion"]); ax[1].imshow(cm, cmap="Blues")
    ax[1].set_xticks(range(3)); ax[1].set_yticks(range(3)); ax[1].set_xticklabels([l[:6] for l in LABELS]); ax[1].set_yticklabels([l[:6] for l in LABELS])
    for i in range(3):
        for j in range(3): ax[1].text(j, i, cm[i, j], ha="center", va="center")
    ax[1].set_title(f"Confusion matrix ({best}, test)"); ax[1].set_xlabel("predicted"); ax[1].set_ylabel("true")
    n, trf, vaf = zip(*lc); ax[2].plot(n, trf, "o-", label="train"); ax[2].plot(n, vaf, "o-", label="held-out test")
    ax[2].set_xlabel("training pairs"); ax[2].set_ylabel("macro-F1"); ax[2].legend(); ax[2].set_title("Learning curve")
    plt.tight_layout(); plt.savefig("results/figures/model_eval.png", dpi=120); plt.close()
    fig, ax = plt.subplots(figsize=(8, 4)); roles = sorted(loro)
    ax.bar(np.arange(len(roles)) - .2, [loro[r]["model_f1"] for r in roles], .4, label="model (role unseen)")
    ax.bar(np.arange(len(roles)) + .2, [loro[r]["baseline_f1"] for r in roles], .4, label="TF-IDF baseline")
    ax.set_xticks(range(len(roles))); ax.set_xticklabels(roles, rotation=60, ha="right"); ax.set_ylabel("macro-F1"); ax.legend()
    ax.set_title("Leave-one-job-category-out generalisation"); plt.tight_layout(); plt.savefig("results/figures/leave_one_role_out.png", dpi=120); plt.close()


if __name__ == "__main__":
    main()

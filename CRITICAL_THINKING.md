# Critical thinking responses (Section 4 of the assignment)

Numbers come from `results/sanity_checks.md`, `results/error_analysis.md`, `results/metrics.json`. They are measured on **synthetic** data (see README §9), so they show *method*, not real-world accuracy.

## 1. How would I verify that a model reporting 98% accuracy is reliable?
Assume it is wrong until it survives these checks (I ran each on my own model):
1. **Majority-class / baseline.** Our majority rate is 41%; the TF-IDF baseline gets 52% accuracy. 98% on a 3-class task with fuzzy labels needs an explanation.
2. **Leakage hunt.** I deliberately added the hidden true components as features: accuracy rose from 0.82 to **0.95** with zero real improvement. Typical leaks: label-derived features, duplicates across train/test, vectorisers fitted on all data, IDs. Check feature importances for one feature dominating, and refit with each top feature removed.
3. **Split protocol.** Split by JD / candidate (GroupKFold), never by pair; test on a *shifted* set. Ours drops from 0.84 (held-out JDs) to 0.77 accuracy on the shifted set, which is the honest signal.
4. **Shuffled-label test.** Shuffling labels must give chance. Ours: macro-F1 0.30.
5. **Noise ceiling.** Estimate what an oracle could reach. Even a model that sees the hidden truth only reaches 0.95 here, so 98% would exceed what the label noise allows.
6. **Beyond accuracy:** per-class recall/F1, confusion matrix, critical-error rate (Suitable↔Unsuitable: 1.45%), calibration (ECE 0.025), per-slice results.

## 2. How would I find the root cause of incorrect predictions?
Treat it as debugging a pipeline, not a model: compare **each stage's output with the truth**. Because I know the generator's hidden truth, `src/error_analysis.py` checks for each wrong prediction: (a) parsed vs true skills/years/education, (b) distance of the latent score to a class threshold, (c) whether info was omitted from the text, (d) unfamiliar terms. Result on 194 test errors: ~50% involve a skill the candidate truly has but the text does not show; ~46% are within 5 points of a boundary (label noise); 12% missing experience/education; **14% are unexplained by these causes = genuine model error**. Slicing by layout showed the big effect: layout A F1 0.91 vs layouts B/C ≈0.70 - i.e. the problem is mostly *extraction*, not the classifier. On real data (no hidden truth) I would do the same with human-annotated parses of ~100 failures, then group by cause and fix the largest bucket first.

## 3. How would I improve performance without more data?
Done in this repo (with measured effects): feature engineering (skill soft-coverage via related skills; "known?" flags), grouped CV + grid search (logreg 0.75 → HistGB 0.80 CV), ablation to see what matters (skills −0.23 F1 when removed; text features ≈ +0.006). Not yet done but would try next, each judged by grouped CV macro-F1 + OOD set: class-weighting / threshold tuning for the middle class; isotonic calibration; stronger regularisation (train 0.92 vs CV 0.80 shows overfitting); monotonic constraints (more coverage must never lower the score); better parsing (the biggest error bucket); data augmentation of the *existing* text (alias swaps, typos, sentence shuffles - label-preserving) for robustness; ensembling HistGB + RF.

## 4. How does the solution handle unseen skills, job roles and candidate profiles?
* **Unseen skills:** required skills that are not in the taxonomy are extracted from explicit list contexts and matched **literally** in the resume (unit test `test_unseen_required_skill_matched_literally`); unfamiliar terms in a resume's skills list are counted (`unknown_ratio`), reported, and reduce the reliability level rather than being silently ignored. Weakness: no semantic understanding of them (a synonym of an unseen skill is missed).
* **Unseen roles:** features are role-agnostic (coverage, gaps, similarity), not role IDs. Leave-one-category-out: macro-F1 **0.80** on a category never seen in training vs 0.82 overall (baseline 0.48).
* **Unseen layouts/profiles:** the shifted set (new JD layout, 3x typos, more unknown tools) gives 0.75 macro-F1 vs 0.82 - a real drop, reported not hidden. Degenerate inputs (empty, 5-word, gibberish) never crash and return low reliability, a capped score, and never "Suitable" (unit-tested).

## 5. How would I monitor performance and detect degradation after deployment? (design - not implemented)
* **Input drift:** weekly PSI / KS on key features (mandatory coverage, years, unknown_ratio, resume length, parse-failure rate, share of JDs with zero extracted skills). Rising `unknown_ratio` = new vocabulary → taxonomy update.
* **Output drift:** label and score distribution, mean confidence, share of `low` reliability; alert on shifts beyond a control band.
* **Outcome feedback:** log recruiter decisions (shortlist/reject), compute rolling macro-F1 / QWK on a delayed-label sample; review a random 1-2% sample plus all high-confidence disagreements.
* **Canary set:** a frozen set of ~200 labelled pairs (like `data/shifted_test.csv`) re-scored on every release; block release if macro-F1 falls >3 points or critical-error rate doubles.
* **Slice monitoring** per job category and resume layout (the slices that failed here), plus consistency checks (harmless edits must not flip labels: 99.6% today).

## 6. Three most significant limitations and how to address them
1. **Synthetic, self-defined labels (circularity).** *Evidence:* the oracle experiment shows how much of the score depends on our own rule, and the OOD drop (0.82→0.75) shows sensitivity to text style alone. Real recruiter judgement is untested. *Fix:* hand-label a few hundred real pairs (two annotators, report Cohen's κ), use them only as an external test set first, then recalibrate / fine-tune; use open skill taxonomies (ESCO, O*NET) to reduce hand-built bias.
2. **Extraction ceiling.** *Evidence:* layouts B/C F1 ≈0.70 vs A 0.91; ~50% of errors involve a skill present but not extracted; the taxonomy has only ~110 skills and unseen skills match only literally. *Fix:* larger taxonomy, section-aware / learned NER, embedding-based semantic matching of skills (e.g. a small open sentence-embedding model - not available offline here), PDF layout handling/OCR. Target: layout-B/C F1 ≥0.80 on the shifted set.
3. **Over-confidence and generalisation gap.** *Evidence:* train macro-F1 0.92 vs CV 0.80; 23 test errors with confidence >0.9; 1.45% critical errors. *Fix:* regularise/prune, calibrate (isotonic), add an abstain/"needs human review" band for low-confidence or low-information cases, and monotonic constraints. Target: critical-error rate <0.5% and high-confidence error count halved.

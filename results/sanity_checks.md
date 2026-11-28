# Sanity checks & evidence for critical-thinking answers

## 1. How to check a 'too good' accuracy number

| experiment | accuracy | macro-F1 | reading |
|---|---|---|---|
| honest: grouped-by-JD CV | 0.816 | 0.802 | reference |
| random pair-level CV (JD seen in training) | 0.815 | 0.801 | no inflation observed: our structured features do not memorise JD identity (grouped split is still the right protocol for unseen JDs) |
| shuffled labels | 0.364 | 0.302 | should be ~chance (0.41 majority rate) |
| + leaked true components as features | 0.952 | 0.951 | inflated by +0.14 accuracy: leakage makes numbers look better without making the model better |

## 2. Ceiling from label noise and hidden information
A model that sees the TRUE hidden components (impossible in practice) reaches only accuracy 0.950 / macro-F1 0.948 (Gaussian label noise sd=4 points near class boundaries). Our honest model gets 0.816 / 0.802, so ~15 F1 points are attributable to information lost in the text and extraction, and the rest of the gap to 100% is irreducible noise. Any claim of ~98% on this task would be suspicious.

## 3. Consistency under harmless edits (250 pairs; skill order, casing/whitespace, filler lines)
Label unchanged: **99.6%**; mean |score change| = 0.05, 95th percentile 0.2. The few residual flips were not investigated individually; likely parser edge cases (case/whitespace handling of section headers) - listed as a known limitation.

## 4. Latency
18 ms per prediction on CPU (including parsing, 2 models and explanation).

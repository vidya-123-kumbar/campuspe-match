# Experiment log (auto-generated from results/experiments.csv, plus development notes)

## Development notes (chronological, what actually happened)

1. **Parser v1 -> v2.** First JD parser reached only 84.7% mandatory-skill precision on the generated JDs (filler sentences such as 'clear communication' were read as requirements; 'CI/CD' was split into 'CI' and 'CD'; 'Full-Stack Engineer' triggered a 'stack:' rule). After fixing these: 97.1% precision, 100% recall (measured against the generator's hidden truth).
2. **Fuzzy matching.** Typos like 'pytroch' were missed at difflib cutoff 0.87; cutoff lowered to 0.84 for items in the Skills section only.
3. **Unseen-skill handling.** Required skills outside the taxonomy are extracted from explicit list contexts and matched literally in the resume; the shifted test set contains such skills in 35% of JDs.
4. **Labelling-rule bug found by a unit test.** With only 2 mandatory skills, a candidate lacking one still got 'Suitable'. Added the business rule 'coverage < 70% can never be Suitable'; data regenerated and ALL results below recomputed.
5. **Low-information guard.** The one-line resume 'Python developer' initially scored 63 (extrapolation from sparse training resumes). Added reliability levels, a score cap at 50 and a Suitable->Partially Suitable downgrade for low-information inputs.
6. **Model selection** used grouped CV only. HistGB won on CV (0.799 vs RF 0.792) and also on the held-out test (0.821 vs 0.812); the gap is within noise, so the choice is not strongly supported. Selection was made on CV only, never on test numbers.
7. **Ablation surprise.** Removing TF-IDF/LSA text features changes macro-F1 by only -0.006 (test) -> text similarity adds almost nothing once structured skill/experience features exist; they are kept for robustness on unfamiliar vocabulary but this is a candidate for removal.

## All logged runs

### cv
| model         | params                                                            |   cv_macro_f1 |   cv_std |   train_macro_f1 |
|:--------------|:------------------------------------------------------------------|--------------:|---------:|-----------------:|
| baseline      | {}                                                                |        0.5189 |   0.0094 |           0.52   |
| logreg        | {"C": 0.1}                                                        |        0.7527 |   0.0131 |           0.7605 |
| logreg        | {"C": 1}                                                          |        0.751  |   0.0143 |           0.7631 |
| logreg        | {"C": 10}                                                         |        0.7503 |   0.0129 |           0.7627 |
| random_forest | {"max_depth": 6, "min_samples_leaf": 1}                           |        0.7649 |   0.0072 |           0.8076 |
| random_forest | {"max_depth": 6, "min_samples_leaf": 5}                           |        0.7636 |   0.0063 |           0.8009 |
| random_forest | {"max_depth": 12, "min_samples_leaf": 1}                          |        0.792  |   0.0093 |           0.964  |
| random_forest | {"max_depth": 12, "min_samples_leaf": 5}                          |        0.7868 |   0.0069 |           0.8973 |
| random_forest | {"max_depth": null, "min_samples_leaf": 1}                        |        0.7843 |   0.0093 |           1      |
| random_forest | {"max_depth": null, "min_samples_leaf": 5}                        |        0.7838 |   0.007  |           0.9106 |
| hist_gb       | {"l2_regularization": 0.0, "learning_rate": 0.05, "max_depth": 3} |        0.7955 |   0.0104 |           0.8328 |
| hist_gb       | {"l2_regularization": 0.0, "learning_rate": 0.05, "max_depth": 6} |        0.7951 |   0.0133 |           0.9307 |
| hist_gb       | {"l2_regularization": 0.0, "learning_rate": 0.1, "max_depth": 3}  |        0.7962 |   0.009  |           0.8756 |
| hist_gb       | {"l2_regularization": 0.0, "learning_rate": 0.1, "max_depth": 6}  |        0.788  |   0.0153 |           0.9904 |
| hist_gb       | {"l2_regularization": 1.0, "learning_rate": 0.05, "max_depth": 3} |        0.7986 |   0.0116 |           0.8327 |
| hist_gb       | {"l2_regularization": 1.0, "learning_rate": 0.05, "max_depth": 6} |        0.7994 |   0.0131 |           0.9212 |
| hist_gb       | {"l2_regularization": 1.0, "learning_rate": 0.1, "max_depth": 3}  |        0.7952 |   0.0117 |           0.8693 |
| hist_gb       | {"l2_regularization": 1.0, "learning_rate": 0.1, "max_depth": 6}  |        0.7898 |   0.0101 |           0.9834 |

### test
| model         | params                                                            |   accuracy |   macro_f1 |    qwk |   critical_error_rate |    ece |
|:--------------|:------------------------------------------------------------------|-----------:|-----------:|-------:|----------------------:|-------:|
| baseline      | {}                                                                |     0.517  |     0.5112 | 0.4683 |                0.0629 | 0.383  |
| logreg        | {"C": 0.1}                                                        |     0.8027 |     0.7864 | 0.8259 |                0.0145 | 0.0302 |
| random_forest | {"max_depth": 12, "min_samples_leaf": 1}                          |     0.8257 |     0.8121 | 0.8488 |                0.0111 | 0.0512 |
| hist_gb       | {"l2_regularization": 1.0, "learning_rate": 0.05, "max_depth": 6} |     0.835  |     0.8213 | 0.8518 |                0.0145 | 0.0253 |

### ood
| model         | params                                                            |   accuracy |   macro_f1 |    qwk |   critical_error_rate |    ece |
|:--------------|:------------------------------------------------------------------|-----------:|-----------:|-------:|----------------------:|-------:|
| baseline      | {}                                                                |     0.4923 |     0.4867 | 0.3993 |                0.0801 | 0.4077 |
| logreg        | {"C": 0.1}                                                        |     0.7148 |     0.6987 | 0.7315 |                0.024  | 0.0399 |
| random_forest | {"max_depth": 12, "min_samples_leaf": 1}                          |     0.7617 |     0.753  | 0.7852 |                0.0128 | 0.0339 |
| hist_gb       | {"l2_regularization": 1.0, "learning_rate": 0.05, "max_depth": 6} |     0.7648 |     0.7539 | 0.791  |                0.0153 | 0.0606 |

### leave_one_role_out
| model   | params                            |   macro_f1 |   baseline_macro_f1 |
|:--------|:----------------------------------|-----------:|--------------------:|
| hist_gb | {"held_out": "backend"}           |     0.7607 |              0.5066 |
| hist_gb | {"held_out": "data_analyst"}      |     0.7866 |              0.4935 |
| hist_gb | {"held_out": "data_scientist"}    |     0.8033 |              0.4947 |
| hist_gb | {"held_out": "devops"}            |     0.8062 |              0.5575 |
| hist_gb | {"held_out": "digital_marketing"} |     0.8122 |              0.3917 |
| hist_gb | {"held_out": "finance"}           |     0.8313 |              0.4771 |
| hist_gb | {"held_out": "frontend"}          |     0.819  |              0.4784 |
| hist_gb | {"held_out": "fullstack"}         |     0.8171 |              0.4929 |
| hist_gb | {"held_out": "hr"}                |     0.7968 |              0.46   |
| hist_gb | {"held_out": "ml_engineer"}       |     0.7782 |              0.5073 |
| hist_gb | {"held_out": "mobile"}            |     0.7616 |              0.4856 |
| hist_gb | {"held_out": "qa"}                |     0.7924 |              0.4385 |
| hist_gb | {"held_out": "sales"}             |     0.8374 |              0.4245 |
| hist_gb | {"held_out": "vlsi"}              |     0.8054 |              0.5021 |

### ablation
| model   | params                    |   test_macro_f1 |   ood_macro_f1 |
|:--------|:--------------------------|----------------:|---------------:|
| hist_gb | {"dropped": "skills"}     |          0.5893 |         0.5333 |
| hist_gb | {"dropped": "experience"} |          0.7983 |         0.7241 |
| hist_gb | {"dropped": "education"}  |          0.8169 |         0.7529 |
| hist_gb | {"dropped": "text"}       |          0.8152 |         0.7464 |
| hist_gb | {"dropped": "quality"}    |          0.8152 |         0.7525 |

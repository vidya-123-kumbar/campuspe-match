# Error analysis (held-out test, 1176 pairs, 194 wrong = 16.5%)

## Performance by job category

| role_jd           |   n |   accuracy |   macro_f1 |
|:------------------|----:|-----------:|-----------:|
| backend           | 140 |      0.764 |      0.759 |
| digital_marketing |  98 |      0.806 |      0.764 |
| mobile            |  70 |      0.8   |      0.772 |
| ml_engineer       |  84 |      0.798 |      0.789 |
| frontend          | 112 |      0.795 |      0.794 |
| hr                |  56 |      0.857 |      0.815 |
| finance           | 112 |      0.839 |      0.821 |
| devops            |  70 |      0.829 |      0.828 |
| vlsi              |  14 |      0.929 |      0.841 |
| qa                |  84 |      0.869 |      0.842 |
| fullstack         |  70 |      0.857 |      0.854 |
| data_analyst      |  84 |      0.857 |      0.859 |
| sales             |  98 |      0.918 |      0.893 |
| data_scientist    |  84 |      0.905 |      0.902 |

## Performance by resume layout

| res_style   |   n |   accuracy |   macro_f1 |
|:------------|----:|-----------:|-----------:|
| B           | 325 |      0.72  |      0.701 |
| C           | 177 |      0.74  |      0.702 |
| A           | 674 |      0.915 |      0.91  |

## Performance by JD layout

| jd_style   |   n |   accuracy |   macro_f1 |
|:-----------|----:|-----------:|-----------:|
| A          | 462 |      0.814 |      0.801 |
| C          | 294 |      0.844 |      0.824 |
| B          | 420 |      0.852 |      0.841 |

## Which mistakes occur

| true               | predicted          |   count |
|:-------------------|:-------------------|--------:|
| Partially Suitable | Unsuitable         |      34 |
| Partially Suitable | Suitable           |      67 |
| Suitable           | Unsuitable         |       5 |
| Suitable           | Partially Suitable |      52 |
| Unsuitable         | Partially Suitable |      24 |
| Unsuitable         | Suitable           |      12 |

Critical errors (Suitable<->Unsuitable): **17** (1.45%); boundary errors (adjacent classes) dominate.

## Root-cause attribution (a wrong prediction can have several causes)

| cause                                                                                    |   wrong_predictions |   share_of_errors |
|:-----------------------------------------------------------------------------------------|--------------------:|------------------:|
| extraction miss: candidate truly has a required skill that the resume text does not show |                  98 |             0.505 |
| near decision boundary / label noise                                                     |                  89 |             0.459 |
| unexplained by rules -> model error                                                      |                  28 |             0.144 |
| missing information: experience/education not stated in resume                           |                  23 |             0.119 |
| many unfamiliar terms in resume                                                          |                   4 |             0.021 |

Mean confidence on correct predictions 0.86 vs wrong 0.65; 23 wrong predictions had confidence > 0.9 (over-confident).

## Case studies

### Case 1: true **Partially Suitable** (score 65.9), predicted **Suitable** (confidence 0.99)
- JD mandatory (truth): ['flask', 'git', 'django']  | parsed: ['java', 'python', 'django', 'flask', 'git']  | min years truth/parsed: 0/None
- Resume true skills: ['django', 'docker', 'etl', 'fastapi', 'flask', 'java', 'nodejs', 'python', 'sql']
- Resume parsed skills: ['django', 'docker', 'etl', 'fastapi', 'flask', 'java', 'nodejs', 'python', 'sql'] | learning: []
- Years true/parsed: 2.59/3.0 | education true/parsed: 2/2 (JD requires 2/2)
- Latent components: {'m': 0.667, 'p': 0.0, 'ex': 1.0, 'ed': 1.0}
- Likely cause: **near decision boundary / label noise**
- Resume excerpt: `Aarav Rao | Summary | Looking for a challenging role to grow my career. Passionate and hardworking professional. 3 years of experience in the industry. | Skills: fastapi, Nodejs, django, data pipelines, SQL, Flask, python, docker, Java, Orbitron | Education | B.Com, Kiwi Systems Institute, 2017 - 2021 | Projects | - Built a pipeline using fastapi. | - Built a tool using Nodejs. | - Built a tool using Django.`

### Case 2: true **Partially Suitable** (score 44.6), predicted **Unsuitable** (confidence 0.98)
- JD mandatory (truth): ['market research', 'salesforce', 'negotiation', 'crm', 'communication']  | parsed: ['communication', 'crm', 'market research', 'negotiation', 'salesforce']  | min years truth/parsed: 0/0
- Resume true skills: ['canva', 'copywriting', 'google ads', 'hubspot', 'sem', 'social media marketing']
- Resume parsed skills: ['canva', 'copywriting', 'google ads', 'hubspot', 'sem', 'social media marketing'] | learning: []
- Years true/parsed: 5.61/5.583333333333333 | education true/parsed: 2/2 (JD requires None/None)
- Latent components: {'m': 0.0, 'p': 0.0, 'ex': 1.0, 'ed': 1.0}
- Likely cause: **near decision boundary / label noise**
- Resume excerpt: `Rohan Rao | Summary | Quick learner with strong team spirit. | Experience | Jun 2023 - Present  BlueOrbit | Sep 2022 - May 2023  Northwind | May 2021 - Aug 2022  Northwind | Skills: social media marketing, Hubspot, google ads, Copywriting, SEM, Canva, KrakenDB, PyForge, Pixelwave | Education | B.Tech in Computer Science, Zephyr Tech Institute, 2015 - 2019 | Projects | - Built a service using social media marketing. | ...`

### Case 3: true **Partially Suitable** (score 41.0), predicted **Unsuitable** (confidence 0.98)
- JD mandatory (truth): ['tableau', 'data cleaning', 'excel', 'data visualization']  | parsed: ['data cleaning', 'data visualization', 'excel', 'tableau']  | min years truth/parsed: 1/1.0
- Resume true skills: ['django', 'git', 'redis', 'rest api']
- Resume parsed skills: ['django', 'git', 'redis', 'rest api'] | learning: []
- Years true/parsed: 1.66/1.6666666666666667 | education true/parsed: 2/2 (JD requires 2/2)
- Latent components: {'m': 0.0, 'p': 0.0, 'ex': 1.0, 'ed': 1.0}
- Likely cause: **near decision boundary / label noise**
- Resume excerpt: `Aarav Das | Summary | Quick learner with strong team spirit. | Experience | Apr 2025 - Present  Kiwi Systems | Skills: git, django, redis, Rest Api, Pixelwave | Education | B.Com, Northwind Institute, 2015 - 2019 | Projects | - Built a tool using GIT. | - Built a module using django. | - Built a tool using redis. | Interests: reading, chess, cricket`

### Case 4: true **Suitable** (score 73.4), predicted **Unsuitable** (confidence 0.52)
- JD mandatory (truth): ['redis', 'sql', 'rest api']  | parsed: ['redis', 'rest api', 'sql']  | min years truth/parsed: 4/4.0
- Resume true skills: ['api testing', 'django', 'docker', 'express', 'fastapi', 'flask', 'git', 'java', 'junit', 'mongodb', 'nodejs', 'postgresql', 'python', 'redis', 'rest api', 'spring boot', 'sql']
- Resume parsed skills: ['express', 'flask', 'spring boot'] | learning: []
- Years true/parsed: 0.0/0.0 | education true/parsed: 2/2 (JD requires 3/3)
- Latent components: {'m': 1.0, 'p': 1.0, 'ex': 0.0, 'ed': 0.5}
- Likely cause: **extraction miss: candidate truly has a required skill that the resume text does not show**
- Resume excerpt: `Sana Das | Summary | Quick learner with strong team spirit. Passionate and hardworking professional. | Experience | - Built a dashboard using expressjs. | - Built a pipeline using Spring. | - Built a tool using flask. | Fresher - no prior work experience | Education | B.Tech in Computer Science, Zephyr Tech Institute, 2019 - 2023`

### Case 5: true **Unsuitable** (score 34.5), predicted **Suitable** (confidence 0.45)
- JD mandatory (truth): ['redis', 'sql', 'rest api']  | parsed: ['redis', 'rest api', 'sql']  | min years truth/parsed: 4/4.0
- Resume true skills: ['ansible', 'django', 'fastapi', 'git', 'java', 'nodejs', 'prometheus', 'rest api']
- Resume parsed skills: ['django', 'java', 'nodejs'] | learning: []
- Years true/parsed: 0.86/0.8333333333333334 | education true/parsed: 2/2 (JD requires 3/3)
- Latent components: {'m': 0.333, 'p': 0.333, 'ex': 0.216, 'ed': 0.5}
- Likely cause: **extraction miss: candidate truly has a required skill that the resume text does not show**
- Resume excerpt: `Meera Sharma | Summary | Quick learner with strong team spirit. Looking for a challenging role to grow my career. | Experience | - Built a module using django. | - Built a pipeline using Node.Js. | - Built a module using JAVA. | Feb 2026 - Present  Zephyr Tech | Education | B.Tech in Computer Science, Northwind Institute, 2012 - 2016 | Interests: reading, chess, cricket`

### Case 6: true **Suitable** (score 95.6), predicted **Partially Suitable** (confidence 0.83)
- JD mandatory (truth): ['hypothesis testing', 'matplotlib', 'pandas', 'scikit-learn']  | parsed: ['hypothesis testing', 'matplotlib', 'pandas', 'scikit-learn']  | min years truth/parsed: 0/0
- Resume true skills: ['data visualization', 'feature engineering', 'hypothesis testing', 'machine learning', 'matplotlib', 'numpy', 'pandas', 'python', 'scikit-learn', 'sql', 'statistics']
- Resume parsed skills: ['hypothesis testing', 'pandas', 'statistics'] | learning: []
- Years true/parsed: 0.0/0.0 | education true/parsed: 3/3 (JD requires None/None)
- Latent components: {'m': 1.0, 'p': 0.667, 'ex': 1.0, 'ed': 1.0}
- Likely cause: **extraction miss: candidate truly has a required skill that the resume text does not show; many unfamiliar terms in resume**
- Resume excerpt: `Aarav Patil | Summary | Passionate and hardworking professional. | Experience | Fresher - no prior work experience | Skills: Statistics, A/B Testing, pandas, Lumio | Education | M.Tech in Computer Science, Zephyr Tech Institute, 2012 - 2016 | Projects | - Built a module using statistical analysis. | - Built a tool using hypothesis testing. | - Built a dashboard using pandas. | Interests: reading, chess, cricket`

### Case 7: true **Suitable** (score 76.3), predicted **Partially Suitable** (confidence 0.77)
- JD mandatory (truth): ['test automation', 'jira', 'selenium', 'postman', 'pytest']  | parsed: ['jira', 'postman', 'pytest', 'selenium', 'test automation']  | min years truth/parsed: 5/5.0
- Resume true skills: ['api testing', 'cypress', 'junit', 'manual testing', 'postman', 'pytest', 'selenium', 'sql', 'test automation']
- Resume parsed skills: ['api testing', 'cypress', 'selenium'] | learning: ['jira']
- Years true/parsed: 0.0/0.0 | education true/parsed: 2/None (JD requires None/None)
- Latent components: {'m': 0.86, 'p': 1.0, 'ex': 0.0, 'ed': 1.0}
- Likely cause: **extraction miss: candidate truly has a required skill that the resume text does not show**
- Resume excerpt: `Anita Patil | Summary | Looking for a challenging role to grow my career. Quick learner with strong team spirit. | Experience | - Built a pipeline using api testing. | - Built a dashboard using Cypress. | - Built a module using Selenium. | Fresher - no prior work experience | Currently learning: Jira | Interests: reading, chess, cricket`

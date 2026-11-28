"""Skill taxonomy: canonical skill -> aliases, role skill pools, and a skill-relatedness table.

Hand-built (documented in README). It is a *knowledge prior*, not the model: it only turns raw text
into features. Skills outside the taxonomy are handled separately (see parsing.py).
"""
import re

# role -> skills (canonical names). A skill may belong to several roles.
ROLE_SKILLS = {
    "data_scientist": ["python", "pandas", "numpy", "scikit-learn", "statistics", "machine learning", "sql",
                       "data visualization", "matplotlib", "hypothesis testing", "feature engineering", "jupyter"],
    "ml_engineer": ["python", "pytorch", "tensorflow", "deep learning", "nlp", "computer vision", "mlops", "docker",
                    "scikit-learn", "transformers", "git", "aws"],
    "backend": ["python", "django", "flask", "fastapi", "java", "spring boot", "nodejs", "express", "sql",
                "postgresql", "mongodb", "rest api", "redis", "docker", "git"],
    "frontend": ["javascript", "typescript", "react", "html", "css", "redux", "nextjs", "tailwind", "rest api", "git",
                 "webpack", "jest"],
    "fullstack": ["react", "nodejs", "javascript", "mongodb", "sql", "rest api", "django", "html", "css", "git",
                  "docker", "typescript"],
    "devops": ["docker", "kubernetes", "aws", "terraform", "jenkins", "ci/cd", "linux", "ansible", "bash", "git",
               "prometheus", "azure"],
    "data_analyst": ["sql", "excel", "power bi", "tableau", "python", "pandas", "statistics", "data visualization",
                     "etl", "data cleaning"],
    "qa": ["selenium", "manual testing", "test automation", "junit", "postman", "jira", "pytest", "api testing", "sql",
           "cypress"],
    "mobile": ["kotlin", "android", "swift", "ios", "flutter", "react native", "dart", "firebase", "rest api", "git"],
    "digital_marketing": ["seo", "sem", "google analytics", "content marketing", "social media marketing",
                          "email marketing", "google ads", "copywriting", "hubspot", "canva"],
    "hr": ["recruitment", "talent acquisition", "onboarding", "payroll", "employee engagement", "hris",
           "interviewing", "performance management", "labour law", "communication"],
    "finance": ["accounting", "tally", "gst", "financial reporting", "excel", "budgeting", "auditing", "taxation",
                "sap", "financial modeling", "bookkeeping"],
    "sales": ["lead generation", "crm", "salesforce", "negotiation", "b2b sales", "cold calling", "account management",
              "communication", "market research"],
    "vlsi": ["verilog", "systemverilog", "vhdl", "rtl design", "fpga", "asic", "cadence", "synopsys",
             "static timing analysis", "tcl", "perl", "python", "linux", "bash"],
}

# canonical -> extra aliases (the canonical name itself is always an alias)
ALIASES = {
    "python": ["python3"], "scikit-learn": ["sklearn", "scikit learn"], "machine learning": ["ml"],
    "deep learning": ["dl", "neural networks"], "nlp": ["natural language processing"],
    "computer vision": ["opencv"], "javascript": ["js", "es6", "ecmascript"], "typescript": ["ts"],
    "nodejs": ["node.js", "node js"], "nextjs": ["next.js", "next js"], "react": ["reactjs", "react.js"],
    "react native": ["react-native"], "postgresql": ["postgres"], "mongodb": ["mongo", "mongo db"],
    "rest api": ["rest apis", "restful api", "restful apis", "restful services"],
    "ci/cd": ["cicd", "ci cd", "continuous integration"], "kubernetes": ["k8s"], "aws": ["amazon web services"],
    "azure": ["microsoft azure"], "power bi": ["powerbi", "power-bi"],
    "excel": ["ms excel", "microsoft excel", "advanced excel"], "sql": ["mysql", "t-sql", "sql server"],
    "data visualization": ["data visualisation", "dashboards"], "mlops": ["ml ops"], "etl": ["data pipelines"],
    "test automation": ["automation testing", "automated testing"], "manual testing": ["manual qa"],
    "api testing": ["api test"], "spring boot": ["springboot", "spring"], "tailwind": ["tailwindcss", "tailwind css"],
    "html": ["html5"], "css": ["css3"], "sem": ["search engine marketing"], "seo": ["search engine optimization"],
    "hris": ["hrms"], "recruitment": ["recruiting"], "talent acquisition": [],
    "b2b sales": ["b2b", "enterprise sales"], "crm": ["customer relationship management"],
    "financial modeling": ["financial modelling"], "labour law": ["labor law", "labour laws"],
    "static timing analysis": ["sta"], "rtl design": ["rtl"], "systemverilog": ["system verilog"],
    "asic": ["asic design"], "fpga": ["fpga design"], "transformers": ["huggingface", "hugging face", "bert"],
    "pytorch": ["torch"], "tensorflow": ["keras"], "hypothesis testing": ["a/b testing", "ab testing"],
    "statistics": ["statistical analysis"], "social media marketing": ["smm", "social media"],
    "google analytics": ["ga4"], "google ads": ["adwords"], "content marketing": ["content writing"],
    "performance management": ["performance appraisal"], "account management": ["key account management"],
    "bash": ["shell scripting"], "express": ["expressjs", "express.js"],
    "data cleaning": ["data wrangling", "data preprocessing"],
}

ALL_SKILLS = sorted({s for v in ROLE_SKILLS.values() for s in v})
ROLES = sorted(ROLE_SKILLS)

# Symmetric relatedness in [0,1]: partial credit when a related skill is possessed
_REL = [
    ("tensorflow", "pytorch", .7), ("django", "flask", .7), ("django", "fastapi", .6), ("flask", "fastapi", .8),
    ("react", "nextjs", .6), ("react", "redux", .5), ("power bi", "tableau", .7), ("selenium", "cypress", .6),
    ("aws", "azure", .6), ("docker", "kubernetes", .4), ("sql", "postgresql", .8), ("sql", "mongodb", .3),
    ("java", "spring boot", .5), ("kotlin", "android", .6), ("swift", "ios", .6), ("flutter", "dart", .7),
    ("react native", "react", .5), ("verilog", "systemverilog", .7), ("verilog", "vhdl", .6),
    ("synopsys", "cadence", .6), ("tally", "sap", .4), ("seo", "sem", .5), ("recruitment", "talent acquisition", .9),
    ("javascript", "typescript", .7), ("nodejs", "express", .6), ("machine learning", "deep learning", .6),
    ("scikit-learn", "machine learning", .6), ("pandas", "numpy", .5), ("tcl", "perl", .4), ("tcl", "python", .3),
    ("bash", "python", .3), ("jenkins", "ci/cd", .7), ("excel", "power bi", .4), ("nlp", "transformers", .6),
    ("deep learning", "pytorch", .5), ("deep learning", "tensorflow", .5), ("accounting", "bookkeeping", .7),
    ("taxation", "gst", .6), ("crm", "salesforce", .7), ("data visualization", "matplotlib", .6),
    ("data visualization", "tableau", .6), ("test automation", "selenium", .6), ("rtl design", "verilog", .6),
    ("fpga", "asic", .4), ("linux", "bash", .5), ("pytest", "python", .3), ("manual testing", "api testing", .4),
    ("email marketing", "content marketing", .4), ("google ads", "sem", .7), ("lead generation", "cold calling", .5),
]
RELATED = {}
for _a, _b, _w in _REL:
    RELATED.setdefault(_a, {})[_b] = _w
    RELATED.setdefault(_b, {})[_a] = _w

# alias -> canonical lookup
ALIAS2CANON = {}
for _s in ALL_SKILLS:
    ALIAS2CANON[_s] = _s
    for _al in ALIASES.get(_s, []):
        ALIAS2CANON.setdefault(_al, _s)

SKILL_RE = re.compile(
    r"(?<![\w+#.])(" + "|".join(re.escape(a) for a in sorted(ALIAS2CANON, key=len, reverse=True)) + r")(?![\w+#])",
    re.I)

# role -> binary vector over ALL_SKILLS (used to infer "which role does this text look like")
def role_vectors():
    import numpy as np
    idx = {s: i for i, s in enumerate(ALL_SKILLS)}
    M = np.zeros((len(ROLES), len(ALL_SKILLS)))
    for r, role in enumerate(ROLES):
        for s in ROLE_SKILLS[role]:
            M[r, idx[s]] = 1
    return M / np.linalg.norm(M, axis=1, keepdims=True)

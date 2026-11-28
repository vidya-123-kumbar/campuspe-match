"""Turn unstructured resume / job-description text into structured fields.

Nothing here is *learned*: it is deterministic extraction (so it cannot leak labels). The ML model
sits on top and learns how to weigh the extracted evidence. Every extractor returns None / empty when
it finds nothing, so downstream code can tell "missing information" from "confirmed mismatch".
"""
import re
import difflib
from datetime import date
from .taxonomy import SKILL_RE, ALIAS2CANON, ALL_SKILLS

TODAY = date(2026, 11, 28)
MONTHS = {m: i + 1 for i, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split())}

SECTION_NAMES = {
    "skills": r"(?:technical |core |key )?skills?(?: summary)?",
    "experience": r"(?:work |professional )?experience|internships?|employment(?: history)?",
    "education": r"education(?:al qualifications?)?|academics?|qualifications?",
    "projects": r"projects?|academic projects?",
    "summary": r"summary|profile|objective|about me",
    "learning": r"currently learning|learning|coursework|relevant coursework|exploring",
    "other": r"certifications?|achievements?|interests?|hobbies|languages|awards",
}
HEADER_RE = re.compile(
    r"^\s*(?P<h>" + "|".join(f"(?P<{k}>{v})" for k, v in SECTION_NAMES.items()) + r")\s*:?\s*(?P<rest>.*)$", re.I)

EDU_PATTERNS = [
    (4, re.compile(r"\bph\.?\s?d\b|\bdoctorate\b", re.I)),
    (3, re.compile(r"\bm\.?\s?tech\b|\bmca\b|\bm\.?\s?sc\b|\bmba\b|\bmaster'?s?\b|\bpost[- ]?graduate\b|\bM\.E\.?(?=[\s,]|$)|\bMS\b", re.I | 0)),
    (2, re.compile(r"\bb\.?\s?tech\b|\bbca\b|\bb\.?\s?sc\b|\bb\.?\s?com\b|\bbachelor'?s?\b|\bB\.E\.?(?=[\s,]|$)|\bgraduate\b|\bundergraduate\b|\bB\.A\.?(?=[\s,]|$)|\bdegree\b", re.I)),
    (1, re.compile(r"\bdiploma\b", re.I)),
]
PREF_CUE = re.compile(r"nice[- ]to[- ]have|good[- ]to[- ]have|preferred|\bplus\b|bonus|desirable|added advantage|"
                      r"an advantage|optional|not mandatory|\bfamiliarity\b|\bexposure to\b", re.I)
MAND_CUE = re.compile(r"requirements?|must[- ]have|required|mandatory|qualifications?|you.ll need|key skills|"
                      r"responsibilities|what we.re looking for|proficien", re.I)
LEARN_CUE = re.compile(r"currently learning|learning|coursework|exploring|familiar with|basic knowledge", re.I)


def edu_level(text):
    """Highest education level mentioned: 0 none, 1 diploma, 2 bachelor, 3 master, 4 phd. None if no mention."""
    best = None
    for lvl, pat in EDU_PATTERNS:
        if pat.search(text):
            best = lvl if best is None else max(best, lvl)
    return best


def find_skills(text):
    return {ALIAS2CANON[m.group(1).lower()] for m in SKILL_RE.finditer(text)}


_ALIAS_LIST = sorted(a for a in ALIAS2CANON if len(a) >= 5)


def fuzzy_skill(item):
    item = item.strip().lower()
    if len(item) < 5 or len(item.split()) > 3:
        return None
    m = difflib.get_close_matches(item, _ALIAS_LIST, n=1, cutoff=0.84)
    return ALIAS2CANON[m[0]] if m else None


def split_sections(text):
    """Return {section: text}. Lines before any header go to 'summary'."""
    secs, cur = {}, "summary"
    for line in text.splitlines():
        m = HEADER_RE.match(line)
        if m and len(line) < 80:
            for k in SECTION_NAMES:
                if m.group(k):
                    cur = k
                    break
            rest = m.group("rest")
            if rest:
                secs[cur] = secs.get(cur, "") + rest + "\n"
            else:
                secs.setdefault(cur, "")
        else:
            secs[cur] = secs.get(cur, "") + line + "\n"
    return secs


_DATE_RE = re.compile(
    r"(?:(?P<sm>jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?,?\s+)?(?P<sy>(?:19|20)\d\d)\s*(?:-|–|—|to)\s*"
    r"(?:(?P<em>jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?,?\s+)?(?P<ey>(?:19|20)\d\d|present|current|now|till date)",
    re.I)


def _months_between(m):
    sy = int(m.group("sy")); sm = MONTHS.get((m.group("sm") or "jan")[:3].lower(), 1)
    ey = m.group("ey").lower()
    if ey.isdigit():
        ey = int(ey); em = MONTHS.get((m.group("em") or "dec")[:3].lower(), 12)
    else:
        ey, em = TODAY.year, TODAY.month
    return max(0, (ey - sy) * 12 + (em - sm) + 1)


def extract_experience_years(secs, text):
    """Years of experience, or None when the resume says nothing about experience."""
    exp_text = secs.get("experience", "")
    cands = []
    ranges = [_months_between(m) for m in _DATE_RE.finditer(exp_text)]
    if ranges:
        cands.append(min(sum(ranges), 480) / 12)
    # explicit statements ("5 years of experience") anywhere except the education section
    non_edu = "\n".join(v for k, v in secs.items() if k != "education")
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\s*(?:of\s+)?(?:\w+\s+){0,3}?experience", non_edu, re.I):
        cands.append(float(m.group(1)))
    for m in re.finditer(r"experience\s*(?:of|:)?\s*(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)", non_edu, re.I):
        cands.append(float(m.group(1)))
    if not ranges:
        months = [int(x) for x in re.findall(r"(\d+)\s*months?", exp_text, re.I)]
        if months:
            cands.append(sum(months) / 12)
    if cands:
        return float(max(cands))
    if re.search(r"\bfresher\b|no (?:prior |work )?experience|recent graduate", text, re.I):
        return 0.0
    return None


def parse_resume(text):
    text = text or ""
    secs = split_sections(text)
    skill_sec = secs.get("skills", "")
    learn_txt = secs.get("learning", "")
    possessed = set()
    for k, v in secs.items():
        if k not in ("learning", "education"):
            possessed |= find_skills(v)
    learning = find_skills(learn_txt) - possessed
    # lines with weak-evidence phrases demote to "learning"
    for line in text.splitlines():
        if LEARN_CUE.search(line) and not HEADER_RE.match(line):
            weak = find_skills(line)
            for s in weak:
                if not any(s in find_skills(l) for l in text.splitlines() if not LEARN_CUE.search(l)):
                    possessed.discard(s); learning.add(s)
    # skills-section items: fuzzy-match typos, count unknown terms
    items = [i.strip() for i in re.split(r"[,|•;\n/·]", skill_sec) if i.strip()]
    unknown, fuzzy = [], 0
    for it in items:
        if find_skills(it) or len(it.split()) > 4:
            continue
        fz = fuzzy_skill(it)
        if fz:
            possessed.add(fz); fuzzy += 1
        else:
            unknown.append(it)
    n_items = max(1, len(items))
    years = extract_experience_years(secs, text)
    edu_src = secs.get("education") or text
    return {
        "skills": possessed, "learning": learning, "years": years,
        "edu": edu_level(edu_src), "n_chars": len(text), "n_words": len(text.split()),
        "has_skill_section": bool(skill_sec.strip()), "unknown_terms": unknown,
        "unknown_ratio": len(unknown) / n_items if skill_sec.strip() else 0.0, "fuzzy_matches": fuzzy,
        "text": text,
    }


def _segments(text):
    for line in text.splitlines():
        if not line.strip():
            yield None
            continue
        for part in re.split(r"(?<=[a-z0-9\)])\.\s+(?=[A-Z])|;", line):
            if part.strip():
                yield part.strip()


_BAD_ITEM = re.compile(r"\d|years?|yrs?|experience|degree|required|requirement|bachelor|master|postgraduate|welcome|job title|we |you |team|opportunit", re.I)


def custom_items(seg, _unused=True):
    """Items from an explicit skill-list context that are NOT in the taxonomy (unseen skills)."""
    s = seg.strip()
    m = re.search(r"(?:must have|good to have|nice to have|stack|bonus)\s*:\s*(.*)$|proficient in\s+(.*)$", s, re.I)
    if s.startswith(("-", "•", "*")):
        body = s.lstrip("-•* ").strip()
        if find_skills(body):
            return []
    elif m:
        body = (m.group(1) or m.group(2) or "")
    else:
        return []
    body = body.split("|")[0]
    items = [i.strip(" .") for i in re.split(r",|\s/\s|\band\b", body) if i.strip(" .")]
    out = []
    for it in items:
        if find_skills(it) or _BAD_ITEM.search(it) or not (1 <= len(it.split()) <= 3) or not re.fullmatch(r"[A-Za-z][A-Za-z .+#-]*", it):
            continue
        out.append(it.lower())
    return out


def parse_jd(text):
    text = text or ""
    mand, pref, state = [], [], "mand"
    for seg in _segments(text):
        if seg is None:
            state = "mand"; continue
        found = find_skills(seg)
        is_pref = bool(PREF_CUE.search(seg))
        if is_pref:
            if found or custom_items(seg, True):
                pref += sorted(found) + custom_items(seg, True)
            elif len(seg.split()) <= 8:
                state = "pref"
            continue
        if MAND_CUE.search(seg) and not found:
            state = "mand"; continue
        bullet = seg.lstrip().startswith(("-", "•", "*"))
        if state == "mand" and found and not bullet and len(found) == 1 and len(seg.split()) > 6 \
                and not MAND_CUE.search(seg):
            found = set()   # a prose/context sentence ("we value clear communication"), not a requirement
        (mand if state == "mand" else pref).extend(sorted(found))
        if not found or seg.lstrip().startswith(("-", "•", "*")) or re.search(r"must have|stack|proficient in", seg, re.I):
            (mand if state == "mand" else pref).extend(custom_items(seg, True))
    mand = list(dict.fromkeys(mand))
    pref = [s for s in dict.fromkeys(pref) if s not in mand]
    # experience requirement
    years, t = None, text
    for m in re.finditer(r"(\d+)\s*\+?\s*(?:-|–|to)\s*(\d+)\s*\+?\s*(?:years?|yrs?)", t, re.I):
        years = max(years or 0, float(m.group(1)))
    t2 = re.sub(r"(\d+)\s*\+?\s*(?:-|–|to)\s*(\d+)\s*\+?\s*(?:years?|yrs?)", " ", t, flags=re.I)
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)", t2, re.I):
        years = max(years or 0, float(m.group(1)))
    if years is None and re.search(r"\bfreshers?\b|entry[- ]level|no experience (?:required|needed)", t, re.I):
        years = 0.0
    # education requirement (ignore degrees only mentioned as preferred)
    req = None
    for seg in _segments(text):
        if seg and not PREF_CUE.search(seg):
            lv = edu_level(seg)
            if lv is not None:
                req = lv if req is None else max(req, lv)
    return {"mandatory": mand, "preferred": pref, "min_years": years, "edu_req": req,
            "n_chars": len(text), "n_words": len(text.split()), "text": text}

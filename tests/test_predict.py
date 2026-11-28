import json
from predict import predict
from src.parsing import parse_jd, parse_resume

JD = "Requirements:\n- Python\n- SQL\n- Statistics\n- 2+ years of experience\n- Bachelor's degree required.\nNice to have:\n- Docker"
GOOD = "Skills: Python, SQL, Statistics, Pandas, Docker\nExperience\nJan 2021 - Present Acme Labs\nEducation\nB.Tech in Computer Science, 2017 - 2021"
KEYS = {"matching_score", "suitability", "matched_skills", "missing_mandatory_requirements", "experience_assessment",
        "qualification_assessment", "explanation", "reliability", "score_meaning"}


def test_schema_and_json():
    o = predict(GOOD, JD)
    assert KEYS <= set(o); json.dumps(o)
    assert 0 <= o["matching_score"] <= 100
    assert o["suitability"] in {"Suitable", "Partially Suitable", "Unsuitable"}


def test_good_beats_bad():
    bad = "Skills: Photoshop, Canva, Copywriting\nEducation\nB.Com 2018 - 2021"
    assert predict(GOOD, JD)["matching_score"] > predict(bad, JD)["matching_score"] + 20


def test_missing_info_is_not_confirmed_mismatch():
    no_exp = "Skills: Python, SQL, Statistics, Pandas, Docker\nEducation\nB.Tech 2017 - 2021"
    assert predict(no_exp, JD)["experience_assessment"]["status"] == "unknown_candidate_experience"
    short = "Experience\nJan 2023 - Jun 2023 Acme\nSkills: Python, SQL, Statistics\nEducation\nB.Tech 2018 - 2022"
    assert predict(short, JD)["experience_assessment"]["status"] == "below_requirement_confirmed"


def test_degenerate_inputs_do_not_crash_and_are_flagged():
    for r, j in [("", JD), (GOOD, ""), ("asdf qwer", "zxcv"), ("Python developer", JD)]:
        o = predict(r, j); json.dumps(o)
        assert o["reliability"]["level"] in {"low", "medium"} and o["suitability"] != "Suitable"


def test_unseen_required_skill_matched_literally():
    jd = "Must have: Python, Quantix\n3+ years of experience"
    pre = "Aarav Rao\nSummary\nBackend engineer who enjoys building reliable services.\n"
    post = "\nExperience\nJan 2020 - Present Acme Labs\nEducation\nB.Tech in Computer Science, 2016 - 2020"
    with_it = pre + "Skills: Python, Quantix, SQL" + post
    without = pre + "Skills: Python, SQL, Pandas" + post
    assert predict(with_it, jd)["matching_score"] > predict(without, jd)["matching_score"]
    assert "quantix" in predict(with_it, jd)["matched_skills"]
    assert predict(without, jd)["suitability"] != "Suitable"   # one of two mandatory skills missing


def test_parsers():
    assert parse_jd(JD)["mandatory"] == ["python", "sql", "statistics"] and parse_jd(JD)["min_years"] == 2
    assert parse_jd(JD)["preferred"] == ["docker"]
    r = parse_resume(GOOD); assert r["edu"] == 2 and r["years"] and r["years"] > 5

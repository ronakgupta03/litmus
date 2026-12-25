from pathlib import Path

from litmus.evidence import EvidenceVault
from litmus.forensics.doc_parser import parse_job_description, parse_resume

KIT_ROOT = Path("/home/asus-ronak/.gemini/antigravity/scratch/litmus/starter-kit")


def test_parse_job_description_unfolds_multiline_and_skips_metadata_and_perks():
    md = (
        "# Full-Stack Intern\n\n"
        "- Company: Example Corp\n"
        "- Duration: 6 months\n\n"
        "## Requirements\n\n"
        "Must have:\n\n"
        "- Java: reads and writes Java 11 with ease,\n"
        "  including collections and exceptions.\n"
        "- Testing: writes unit tests.\n\n"
        "Nice to have:\n\n"
        "- SQL basics: simple queries and joins.\n\n"
        "## What we offer\n\n"
        "- A monthly stipend and mentor.\n"
    )
    parsed = parse_job_description(md)
    assert parsed.role_title == "Full-Stack Intern"
    assert len(parsed.requirements) == 3
    assert [r.priority for r in parsed.requirements] == ["must_have", "must_have", "nice_to_have"]
    assert "including collections and exceptions." in parsed.requirements[0].text
    assert all("stipend" not in r.text.lower() for r in parsed.requirements)
    assert all("company:" not in r.text.lower() for r in parsed.requirements)

    vault = EvidenceVault(repos={}, resume_text="", job_description_text=md, build_texts={})
    for req in parsed.requirements:
        assert vault.add_job_description(req.raw_quote) is not None


def test_parse_resume_extracts_projects_identity_and_redacts_pii():
    txt = (
        "Rimjhim Hazarika\n"
        "rimjhim.hazarika@mailbox.example | Nagaon, Assam | https://gitforge.example/rimjhim-hz\n\n"
        "EDUCATION\n"
        "B.Tech in CSE, Kopili Institute of Engineering and Technology, Nagaon\n"
        "2023 - 2027 | CGPA 8.7 / 10\n\n"
        "SKILLS\n"
        "Languages: Java, Python\n\n"
        "PROJECTS\n"
        "Campus Eats - canteen food ordering backend (Java) | Feb 2026 - Mar 2026\n"
        "https://gitforge.example/rimjhim-hz/campus-eats\n"
        "- Built the complete backend in plain Java.\n"
        "- Wrote 52 unit tests on a custom runner.\n\n"
        "ACHIEVEMENTS\n"
        "- Intra-college coding contest finalist.\n"
    )
    parsed = parse_resume(txt)
    assert parsed.identity.full_name == "Rimjhim Hazarika"
    assert "rimjhim.hazarika@mailbox.example" in parsed.identity.emails
    assert "rimjhim-hz" in parsed.identity.handles

    assert len(parsed.projects) == 1
    proj = parsed.projects[0]
    assert proj.name == "Campus Eats"
    assert proj.repo_slug == "campus-eats"
    assert len(proj.claims) == 2

    # PII must NEVER appear in redacted_text sent to LLM
    redacted_lower = parsed.redacted_text.lower()
    for pii in ("rimjhim", "hazarika", "nagaon", "assam", "kopili", "8.7", "mailbox.example", "rimjhim-hz"):
        assert pii not in redacted_lower
    assert "Campus Eats" in parsed.redacted_text
    assert "Java, Python" in parsed.redacted_text


def test_parsers_handle_all_starter_kit_jds_and_resumes_cleanly():
    if not KIT_ROOT.is_dir():
        return
    jd_paths = sorted(KIT_ROOT.glob("candidates/candidate_*/job_description.md")) + [
        KIT_ROOT / "ranking" / "job_description.md"
    ]
    assert len(jd_paths) == 7
    for jd_path in jd_paths:
        md = jd_path.read_text(encoding="utf-8")
        parsed_jd = parse_job_description(md)
        assert len(parsed_jd.requirements) == 6, f"Unexpected req count in {jd_path}"
        vault = EvidenceVault(repos={}, resume_text="", job_description_text=md, build_texts={})
        for req in parsed_jd.requirements:
            assert vault.add_job_description(req.raw_quote) is not None

    resume_paths = sorted(KIT_ROOT.glob("candidates/candidate_*/resume.txt"))
    assert len(resume_paths) == 6
    for r_path in resume_paths:
        txt = r_path.read_text(encoding="utf-8")
        parsed_res = parse_resume(txt)
        assert len(parsed_res.projects) == 2, f"Unexpected project count in {r_path}"
        assert parsed_res.identity.full_name
        assert parsed_res.identity.full_name.lower() not in parsed_res.redacted_text.lower()
        vault = EvidenceVault(repos={}, resume_text=txt, job_description_text="", build_texts={})
        for proj in parsed_res.projects:
            assert proj.repo_slug is not None
            assert len(proj.claims) >= 2
            for claim in proj.claims:
                assert vault.add_resume(claim) is not None

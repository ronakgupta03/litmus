import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NB_PATH = ROOT / "notebooks" / "kaggle_submission.ipynb"


def test_kaggle_notebook_follows_exact_competition_contract():
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 3

    # Hard competition rule: last cell MUST be literally `from harness import run` + `run(LitmusCopilot())`
    last_src = "".join(code_cells[-1]["source"]).strip()
    assert last_src == "from harness import run\nrun(LitmusCopilot())"

    # Must pin versions and set HF_HUB_OFFLINE after setup
    all_src = "\n".join("".join(c["source"]) for c in code_cells)
    assert "pydantic==2.11.4" in all_src
    assert "llama-cpp-python==0.3.8" in all_src
    assert "HF_HUB_OFFLINE" in all_src
    assert "STARTER_KIT_DIR" in all_src

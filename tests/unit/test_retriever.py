from __future__ import annotations

import subprocess
from pathlib import Path

from litmus.evidence import EvidenceVault
from litmus.forensics.code_indexer import index_repository
from litmus.forensics.doc_parser import CandidateIdentity
from litmus.retriever import CodeRetriever, tokenize_code


def test_tokenize_code_splits_camel_and_snake_case():
    tokens = tokenize_code("MenuSearchTest.rank_by_price")
    assert "menu" in tokens
    assert "search" in tokens
    assert "test" in tokens
    assert "rank" in tokens
    assert "price" in tokens


def test_code_retriever_ranks_matching_chunks_deterministically(tmp_path: Path):
    repo = tmp_path / "demo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "wallet.py").write_text(
        "class WalletLedger:\n    def debit_paise(self, amount):\n        if amount <= 0:\n            raise ValueError('bad')\n        return amount\n",
        encoding="utf-8",
    )
    (repo / "src" / "menu.py").write_text(
        "def filter_veg_items(items, max_price):\n    return [i for i in items if i['veg'] and i['price'] <= max_price]\n",
        encoding="utf-8",
    )
    env = {
        "GIT_AUTHOR_NAME": "Dev",
        "GIT_AUTHOR_EMAIL": "dev@example.com",
        "GIT_COMMITTER_NAME": "Dev",
        "GIT_COMMITTER_EMAIL": "dev@example.com",
        "PATH": "/usr/bin:/bin:/usr/local/bin",
    }
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, env=env, capture_output=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True, env=env, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, env=env, capture_output=True)

    vault = EvidenceVault(repos={"demo": str(repo)}, resume_text="", job_description_text="", build_texts={})
    idx = index_repository("demo", str(repo), CandidateIdentity(full_name="Dev"), vault)
    retriever = CodeRetriever(idx.chunks)

    hits1 = retriever.query("How does WalletLedger debit paise handle invalid amounts?", top_k=2)
    hits2 = retriever.query("How does WalletLedger debit paise handle invalid amounts?", top_k=2)
    assert hits1 == hits2
    assert len(hits1) >= 1
    assert hits1[0].chunk.path == "src/wallet.py"
    assert hits1[0].chunk.evidence_id is not None

    veg_hits = retriever.query("vegetarian menu filter max price", top_k=2)
    assert veg_hits[0].chunk.path == "src/menu.py"

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "results" / "frozen" / "real_dataset.csv"
POPQA_PATH = ROOT / "data" / "processed" / "popqa_clean.csv"
OUT_PATH = ROOT / "results" / "frozen" / "mention_counts.csv"
CORPUS_NAME = "NeelNanda/pile-10k"
TOKEN_RE = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def count_phrases(documents: Iterable[str], phrases: Iterable[str]) -> dict[str, int]:
    """Count case-insensitive whole-phrase occurrences of each phrase in the documents."""
    targets: dict[int, dict[tuple, str]] = {}
    counts: dict[str, int] = {}
    for phrase in phrases:
        tokens = tuple(tokenize(phrase)) if isinstance(phrase, str) else ()
        counts[phrase] = 0
        if tokens:
            targets.setdefault(len(tokens), {})[tokens] = phrase
    found: Counter = Counter()
    for doc in documents:
        tokens = tokenize(doc)
        for n, table in targets.items():
            for i in range(len(tokens) - n + 1):
                key = tuple(tokens[i:i + n])
                if key in table:
                    found[table[key]] += 1
    counts.update(found)
    return counts


def load_corpus(corpus_path: Path | None) -> Iterable[str]:
    """Yield documents from a local .jsonl (field "text") or .txt file, else download pile-10k."""
    if corpus_path is None:
        from datasets import load_dataset
        return (row["text"] for row in load_dataset(CORPUS_NAME, split="train"))
    if corpus_path.suffix == ".jsonl":
        return (json.loads(line)["text"] for line in corpus_path.open(encoding="utf-8") if line.strip())
    return iter([corpus_path.read_text(encoding="utf-8")])


def build_mention_table(entities: pd.DataFrame, documents: Iterable[str]) -> pd.DataFrame:
    """entities has columns id, subj, obj; returns the mention-count table."""
    phrases = set(entities["subj"].dropna()) | set(entities["obj"].dropna())
    counts = count_phrases(documents, phrases)
    out = pd.DataFrame({"id": entities["id"].to_numpy()})
    out["subject_mentions"] = entities["subj"].map(counts).fillna(0).astype(int).to_numpy()
    out["object_mentions"] = entities["obj"].map(counts).fillna(0).astype(int).to_numpy()
    out["subject_mentions_log"] = np.log1p(out["subject_mentions"])
    out["object_mentions_log"] = np.log1p(out["object_mentions"])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Count entity mentions in a Pile sample.")
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    parser.add_argument("--popqa", type=Path, default=POPQA_PATH)
    parser.add_argument("--corpus-path", type=Path, default=None,
                        help="local .jsonl (field text) or .txt; default downloads pile-10k")
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    args = parser.parse_args()

    ids = pd.read_csv(args.dataset, usecols=["id"])
    popqa = pd.read_csv(args.popqa, usecols=["id", "subj", "obj"])
    entities = ids.merge(popqa, on="id", how="left", validate="one_to_one")
    if len(entities) != len(ids):
        sys.exit("entity join changed the row count")
    table = build_mention_table(entities, load_corpus(args.corpus_path))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    print(f"rows: {len(table)}")
    print(f"zero subject mentions: {(table['subject_mentions'] == 0).mean():.1%}")
    print(f"zero object mentions: {(table['object_mentions'] == 0).mean():.1%}")


if __name__ == "__main__":
    main()

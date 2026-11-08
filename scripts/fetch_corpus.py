"""Download the documents in data/sources.csv and store their text in data/text/.

    python scripts/fetch_corpus.py

About 68 MB is downloaded (nearly all of it the 22 CGSpace PDFs). Files
already stored are skipped, so it can be re-run after a dropped connection.
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ragbench.fetch import fetch_all  # noqa: E402
from ragbench.sources import load_sources  # noqa: E402


def main() -> None:
    outcome = fetch_all(load_sources())
    for doc_id, result in outcome.items():
        print(f"{doc_id}: {result}")
    print(Counter(r.split(",")[0] for r in outcome.values()))


if __name__ == "__main__":
    main()

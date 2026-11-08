"""Write data/sources.csv: the document list, pinned to exact versions.

Only metadata is requested here (the latest revision ID of each article). No
article text is downloaded; that is done by scripts/fetch_corpus.py.

Re-running this pins newer revisions and so changes the corpus. The committed
list is the one the questions were built from.

    python scripts/pin_sources.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ragbench.sources import FIELDS, HEADERS  # noqa: E402

WIKIPEDIA_TITLES = [
    # Crops
    "Maize", "Sorghum", "Cassava", "Phaseolus vulgaris", "Finger millet",
    "Pearl millet", "Teff", "Cowpea", "Pigeon pea", "Sweet potato", "Matoke",
    "Ensete ventricosum", "Coffee production in Ethiopia",
    "Coffee production in Kenya", "Tea production in Kenya",
    # Pests and diseases
    "Fall armyworm", "Maize lethal necrosis disease",
    "Cassava brown streak virus disease", "Cassava mosaic viruses",
    "Banana Xanthomonas wilt", "Banana bunchy top virus", "Striga",
    "Stem rust", "Ug99", "Hemileia vastatrix", "Colletotrichum kahawae",
    "Desert locust", "2019–2022 locust infestation", "Aflatoxin",
    "Rift Valley fever",
    # Hazards and climate drivers
    "2011 East Africa drought", "Horn of Africa drought (2020–2023)",
    "2023 African Great Lakes floods", "2024 Kenya–Tanzania floods",
    "Indian Ocean Dipole", "El Niño–Southern Oscillation",
    "Intertropical Convergence Zone", "Climate of Ethiopia",
    "Geography of Kenya", "Geography of Uganda", "Geography of Tanzania",
    "Ethiopian Highlands", "Horn of Africa", "Desertification", "Soil erosion",
    # Countries
    "Agriculture in Kenya", "Agriculture in Ethiopia", "Agriculture in Uganda",
    "Agriculture in Tanzania", "Agriculture in Somalia",
    "Climate change in Kenya", "Climate change in Ethiopia",
    "Climate change in Uganda", "Climate change in Tanzania",
    "Climate change in Somalia", "Climate change in Africa",
    # Adaptation and institutions
    "Effects of climate change on agriculture", "Climate-smart agriculture",
    "Conservation agriculture", "Push–pull agricultural pest management",
    "Drought tolerance", "Index-based insurance", "Rainwater harvesting",
    "Agroforestry", "Food security", "Pastoralism",
    "Famine Early Warning Systems Network",
    "International Maize and Wheat Improvement Center",
    "International Crops Research Institute for the Semi-Arid Tropics",
]

WIKI_API = "https://en.wikipedia.org/w/api.php"


def wikipedia_rows(session: requests.Session) -> list[dict]:
    rows = []
    for start in range(0, len(WIKIPEDIA_TITLES), 40):
        batch = WIKIPEDIA_TITLES[start:start + 40]
        params = {"action": "query", "format": "json", "prop": "info",
                  "titles": "|".join(batch)}
        pages = session.get(WIKI_API, params=params, timeout=60).json()["query"]["pages"]
        by_title = {p["title"]: p for p in pages.values()}
        for title in batch:
            page = by_title.get(title)
            if page is None or "missing" in page:
                raise SystemExit(f"Wikipedia article not found: {title}")
            rows.append({
                "doc_id": "wiki:" + title.replace(" ", "_"),
                "kind": "wikipedia",
                "title": title,
                "url": f"https://en.wikipedia.org/w/index.php?oldid={page['lastrevid']}",
                "version": str(page["lastrevid"]),
                "licence": "CC-BY-SA-4.0",
                "size_bytes": str(page["length"]),
            })
    return rows


def main() -> None:
    session = requests.Session()
    session.headers.update(HEADERS)
    rows = wikipedia_rows(session)
    out = ROOT / "data" / "sources.csv"
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    total = sum(int(r["size_bytes"]) for r in rows)
    print(f"{len(rows)} documents, {total / 1e6:.1f} MB as listed, written to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

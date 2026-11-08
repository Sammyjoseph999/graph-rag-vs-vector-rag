"""Write data/sources.csv: the document list, pinned to exact versions.

Only catalogue metadata is requested here (Wikipedia revision IDs, CGSpace
licence tags and file sizes). No document text is downloaded; that is done by
scripts/fetch_corpus.py.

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

# CGSpace items whose catalogue record says CC BY 4.0. The licence is checked
# again on each PDF's own text when it is fetched.
CGSPACE_HANDLES = [
    # Kenya County Climate Risk Profiles, 2021 series
    "10568/115038", "10568/115065", "10568/115073", "10568/115071",
    "10568/115037", "10568/115067", "10568/115066", "10568/115070",
    "10568/115039", "10568/115068", "10568/115069", "10568/115072",
    "10568/115064", "10568/115063",
    # Regional and thematic
    "10568/177862",  # Climate Risk Profile for East Africa (2025)
    "10568/155160",  # Climate, peace and security: Kenya
    "10568/135699",  # Resilient food systems and climate security in Kenya
    "10568/168819",  # Climate resilience in West Pokot County
    "10568/137562",  # The ABC of crop insurance
    "10568/114409",  # Translating climate-smart agriculture policies into action
    "10568/179464",  # Maize resilience through bundled climate-smart solutions
    "10568/179463",  # Impact of bundled climate-smart solutions on maize
]

WIKI_API = "https://en.wikipedia.org/w/api.php"
CGSPACE_API = "https://cgspace.cgiar.org/server/api"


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
                "pages": "",
                "file_id": "",
            })
    return rows


def _meta(metadata: dict, key: str) -> str:
    return "; ".join(v["value"] for v in metadata.get(key, []))


def cgspace_rows(session: requests.Session) -> list[dict]:
    rows = []
    for handle in CGSPACE_HANDLES:
        item = session.get(f"{CGSPACE_API}/pid/find", params={"id": f"hdl:{handle}"},
                           timeout=60).json()
        meta = item["metadata"]
        licence = _meta(meta, "dcterms.license")
        if licence != "CC-BY-4.0":
            raise SystemExit(f"{handle} is not tagged CC-BY-4.0 (found {licence!r})")
        bundles = session.get(item["_links"]["bundles"]["href"], timeout=60).json()
        original = [b for b in bundles["_embedded"]["bundles"] if b["name"] == "ORIGINAL"]
        files = session.get(original[0]["_links"]["bitstreams"]["href"], timeout=60).json()
        pdfs = [f for f in files["_embedded"]["bitstreams"] if f["name"].lower().endswith(".pdf")]
        if not pdfs:
            raise SystemExit(f"{handle} has no PDF file")
        pdf = max(pdfs, key=lambda f: f["sizeBytes"])
        rows.append({
            "doc_id": "cgspace:" + handle.split("/")[1],
            "kind": "cgspace",
            "title": _meta(meta, "dc.title"),
            "url": f"https://hdl.handle.net/{handle}",
            "version": _meta(meta, "dcterms.issued"),
            "licence": licence,
            "size_bytes": str(pdf["sizeBytes"]),
            "pages": _meta(meta, "dcterms.extent"),
            "file_id": pdf["uuid"],
        })
    return rows


def main() -> None:
    session = requests.Session()
    session.headers.update(HEADERS)
    rows = wikipedia_rows(session) + cgspace_rows(session)
    out = ROOT / "data" / "sources.csv"
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    total = sum(int(r["size_bytes"]) for r in rows)
    print(f"{len(rows)} documents, {total / 1e6:.1f} MB as listed, written to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

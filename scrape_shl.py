"""
SHL Product Catalog Scraper
============================
Scrapes the SHL product catalog at:
  https://www.shl.com/solutions/products/product-catalog/
Extracts ONLY items from the 'Individual Test Solutions' table.
Skips 'Pre-packaged Job Solutions'.

For each item it captures:
  - name            : exact product name
  - url             : absolute catalog URL for that product
  - test_types      : list of type codes present (K, P, A, B, C, E, S, …)
  - remote_testing  : bool – whether remote testing is supported
  - adaptive_irt    : bool – whether adaptive/IRT is supported

Outputs a clean JSON file: SHL.json

Page structure (confirmed by inspection):
  - URL pattern:  ?type=2&start=0, ?type=2&start=12, …
  - Two <table> elements per page.  The FIRST has "Pre-packaged Job Solutions"
    as its first <th>, the SECOND has "Individual Test Solutions".
  - Green dot  → <span class="catalogue__circle -yes">
  - Type badge → <span class="product-catalogue__key">K</span>
"""

import json
import time
import logging
from typing import Optional

import requests
from bs4 import BeautifulSoup

# ── Config ───────────────────────────────────────────────────────────────────
BASE_URL    = "https://www.shl.com"
CATALOG_URL = f"{BASE_URL}/solutions/products/product-catalog/"

# type=1 paginates Individual Test Solutions.
#   start=0  → two tables: Pre-packaged (1st) + Individual (2nd)
#   start=12+ → one table: Individual Test Solutions only
PAGE_TYPE  = 1
PAGE_SIZE  = 12          # SHL shows up to 12 rows per table per page
MAX_PAGES  = 100         # safety cap
DELAY_SEC  = 1.0         # polite pause between requests
OUTPUT_FILE = "SHL.json"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Referer": "https://www.shl.com/solutions/products/product-catalog/",
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ── Helpers ──────────────────────────────────────────────────────────────────

def fetch_page(session: requests.Session, start: int) -> Optional[BeautifulSoup]:
    """Fetch one catalog page."""
    params = {"type": PAGE_TYPE, "start": start}
    try:
        resp = session.get(CATALOG_URL, params=params, headers=HEADERS, timeout=30)
        resp.raise_for_status()
        log.debug("Fetched %s (%.0f KB)", resp.url, len(resp.content) / 1024)
        return BeautifulSoup(resp.text, "html.parser")
    except requests.RequestException as exc:
        log.error("Failed to fetch page (start=%d): %s", start, exc)
        return None


def has_green_dot(td) -> bool:
    """
    Return True if a <td> contains a green (positive) status circle.
    Confirmed selector: <span class="catalogue__circle -yes">
    """
    return bool(td.find("span", class_=lambda c: c and "-yes" in c))


def get_individual_table(soup: BeautifulSoup):
    """
    Page structure (type=1):
      start=0  → two <table> elements:
                   [0] Pre-packaged Job Solutions  (we skip this)
                   [1] Individual Test Solutions   (we want this)
      start>0  → one <table>: Individual Test Solutions

    Strategy: search all tables for one whose first <th> says
    'Individual Test Solutions'. If none found by header text,
    and there is exactly ONE table, assume it IS the Individual table
    (this handles start>0 pages where the header renders differently
    or is absent).
    """
    tables = soup.find_all("table")
    if not tables:
        return None

    # First try: match by header text
    for table in tables:
        first_th = table.find("th")
        if first_th and "individual test solutions" in first_th.get_text(strip=True).lower():
            return table

    # Fallback: if only one table exists, it must be the Individual table
    # (on pages start>0 with type=1, only the Individual table renders)
    if len(tables) == 1:
        # Confirm it's NOT a Pre-packaged table
        first_th = tables[0].find("th")
        if first_th and "pre-packaged" in first_th.get_text(strip=True).lower():
            return None  # wrong table — skip
        return tables[0]

    return None


def parse_rows(soup: BeautifulSoup) -> list[dict]:
    """Extract product rows from the Individual Test Solutions table."""
    items: list[dict] = []

    table = get_individual_table(soup)
    if table is None:
        log.debug("Individual Test Solutions table not found on this page.")
        return items

    for tr in table.find_all("tr"):
        # Skip header rows (they have <th> not <td>)
        cells = tr.find_all("td")
        if len(cells) < 4:
            continue

        # ── Column 0: Product name + URL ──────────────────────────────────
        anchor = cells[0].find("a")
        if not anchor:
            continue
        name = anchor.get_text(strip=True)
        href = anchor.get("href", "")
        product_url = href if href.startswith("http") else BASE_URL + href

        # ── Column 1: Remote Testing ───────────────────────────────────────
        remote_testing = has_green_dot(cells[1])

        # ── Column 2: Adaptive / IRT ───────────────────────────────────────
        adaptive_irt = has_green_dot(cells[2])

        # ── Column 3: Test Type codes ──────────────────────────────────────
        # Confirmed selector: <span class="product-catalogue__key">K</span>
        type_spans = cells[3].find_all("span", class_=lambda c: c and "product-catalogue__key" in c)
        test_types = [s.get_text(strip=True) for s in type_spans if s.get_text(strip=True)]

        items.append({
            "name":           name,
            "url":            product_url,
            "test_types":     test_types,
            "remote_testing": remote_testing,
            "adaptive_irt":   adaptive_irt,
        })

    return items


# ── Main scraping loop ───────────────────────────────────────────────────────

def scrape_catalog() -> list[dict]:
    session = requests.Session()
    all_items: list[dict] = []
    seen_names: set[str] = set()

    for page_num in range(MAX_PAGES):
        start = page_num * PAGE_SIZE
        log.info("Fetching page %d  (start=%d) …", page_num + 1, start)

        soup = fetch_page(session, start)
        if soup is None:
            log.warning("No page returned — stopping.")
            break

        rows = parse_rows(soup)
        log.info("  Parsed %d row(s) from Individual Test Solutions table.", len(rows))

        if not rows:
            log.info("No rows on this page → end of catalog.")
            break

        new_items = [r for r in rows if r["name"] not in seen_names]
        if not new_items:
            log.info("All rows already seen → stopping to avoid infinite loop.")
            break

        for item in new_items:
            seen_names.add(item["name"])
        all_items.extend(new_items)

        log.debug("  Running total: %d items.", len(all_items))
        time.sleep(DELAY_SEC)

    return all_items


def main():
    log.info("SHL catalog scrape — Individual Test Solutions only")
    items = scrape_catalog()
    log.info("Total items: %d", len(items))

    # Sanity check breakdown
    k_count = sum(1 for i in items if "K" in i["test_types"])
    p_count = sum(1 for i in items if "P" in i["test_types"])
    log.info("  With Knowledge  (K): %d", k_count)
    log.info("  With Personality(P): %d", p_count)

    catalog = {
        "source":   CATALOG_URL,
        "category": "Individual Test Solutions",
        "total":    len(items),
        "items":    items,
    }
    with open(OUTPUT_FILE, "w", encoding="utf-8") as fh:
        json.dump(catalog, fh, indent=2, ensure_ascii=False)

    log.info("Written to %s ✓", OUTPUT_FILE)


if __name__ == "__main__":
    main()

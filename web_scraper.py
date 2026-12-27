"""
CodeAlpha Data Analytics Internship - Task 1: Web Scraping
==========================================================

Scrapes the full book catalogue from https://books.toscrape.com/ (a public
sandbox website built specifically for practising web scraping).

For every book the script extracts:
    1. title         - full book title
    2. category      - genre/category (e.g. Poetry, Mystery, Travel)
    3. price_gbp     - price as a float (cleaned from "£51.77")
    4. rating        - star rating as an integer 1-5 (mapped from "Three")
    5. availability  - text such as "In stock"
    6. in_stock      - True / False flag derived from availability
    7. product_url   - link to the book's detail page
    8. image_url     - link to the cover image

Strategy: visit the home page, collect every category link, then walk through
each category and follow the "next" button until the last page (pagination).
Scraping by category means we get the category name without having to open
all 1000 individual product pages.

Usage:
    python web_scraper.py                       # scrape everything
    python web_scraper.py --max-categories 3    # quick test run
    python web_scraper.py --delay 2 --output my_data.csv
"""

import argparse
import re
import time
from urllib.parse import urljoin

import pandas as pd
import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
BASE_URL = "https://books.toscrape.com/"
OUTPUT_FILE = "scraped_dataset.csv"
REQUEST_DELAY = 1.0   # seconds to wait between requests (be polite!)
TIMEOUT = 10          # seconds before a request is abandoned

# A descriptive User-Agent identifies our script honestly to the server.
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (compatible; CodeAlphaInternScraper/1.0; "
        "educational purpose)"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

# The site stores ratings as words in a CSS class, e.g. "star-rating Three".
RATING_MAP = {"One": 1, "Two": 2, "Three": 3, "Four": 4, "Five": 5}


# --------------------------------------------------------------------------- #
# Networking helpers
# --------------------------------------------------------------------------- #
def create_session() -> requests.Session:
    """Build a requests Session that automatically retries failed requests."""
    session = requests.Session()
    session.headers.update(HEADERS)

    # Retry up to 3 times on temporary server errors, waiting a little longer
    # after each failure (backoff_factor). Helps with flaky connections.
    retry_policy = Retry(
        total=3,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
    )
    session.mount("https://", HTTPAdapter(max_retries=retry_policy))
    session.mount("http://", HTTPAdapter(max_retries=retry_policy))
    return session


def fetch_page(session: requests.Session, url: str, delay: float):
    """
    Download a page and return it as a BeautifulSoup object.
    Returns None if the request fails, so the caller can skip it gracefully.
    """
    try:
        time.sleep(delay)  # polite delay BEFORE every request
        response = session.get(url, timeout=TIMEOUT)
        response.raise_for_status()  # raises HTTPError for 4xx / 5xx codes

        # The site doesn't declare its encoding, so requests would guess
        # ISO-8859-1 and turn "£" into "Â£". Force UTF-8 to avoid that.
        response.encoding = "utf-8"
        return BeautifulSoup(response.text, "html.parser")

    except requests.exceptions.HTTPError as err:
        print(f"  [HTTP error] {url} -> {err}")
    except requests.exceptions.ConnectionError:
        print(f"  [Connection error] Could not reach {url}")
    except requests.exceptions.Timeout:
        print(f"  [Timeout] {url} took longer than {TIMEOUT}s")
    except requests.exceptions.RequestException as err:
        print(f"  [Request error] {url} -> {err}")
    return None


# --------------------------------------------------------------------------- #
# Parsing helpers
# --------------------------------------------------------------------------- #
def get_categories(soup: BeautifulSoup) -> list[dict]:
    """Read the sidebar on the home page and return every category + URL."""
    categories = []
    # The first <ul> is "Books" (all books); the nested <ul> has the genres.
    for link in soup.select("div.side_categories ul li ul li a"):
        categories.append(
            {
                "name": link.get_text(strip=True),
                "url": urljoin(BASE_URL, link["href"]),
            }
        )
    return categories


def parse_book(article, page_url: str, category: str) -> dict | None:
    """
    Extract raw fields from a single <article class="product_pod"> element.
    Returns None if the book is missing a critical element.
    """
    try:
        link = article.h3.a
        # The visible text is truncated ("A Light in the ..."); the full
        # title lives in the 'title' attribute of the link.
        title = link["title"]
        product_url = urljoin(page_url, link["href"])

        price_text = article.select_one("p.price_color").get_text()

        # Rating is the second CSS class: ["star-rating", "Three"]
        rating_text = article.select_one("p.star-rating")["class"][1]

        availability = article.select_one("p.instock.availability").get_text()

        image_src = article.select_one("div.image_container img")["src"]
        image_url = urljoin(page_url, image_src)

        return {
            "title": title,
            "category": category,
            "price_raw": price_text,
            "rating_raw": rating_text,
            "availability": availability,
            "product_url": product_url,
            "image_url": image_url,
        }
    except (AttributeError, KeyError, IndexError, TypeError) as err:
        # One malformed book must not crash the entire scrape.
        print(f"  [Parse warning] Skipping a book ({err})")
        return None


def scrape_category(session, category: dict, delay: float) -> list[dict]:
    """Scrape every page (pagination) of one category and return its books."""
    books = []
    page_url = category["url"]
    page_number = 1

    while page_url:
        print(f"  Page {page_number}: {page_url}")
        soup = fetch_page(session, page_url, delay)
        if soup is None:
            break  # give up on this category if a page can't be loaded

        for article in soup.select("article.product_pod"):
            book = parse_book(article, page_url, category["name"])
            if book:
                books.append(book)

        # Pagination: follow the "next" button until it no longer exists.
        next_link = soup.select_one("li.next > a")
        page_url = urljoin(page_url, next_link["href"]) if next_link else None
        page_number += 1

    return books


# --------------------------------------------------------------------------- #
# Data cleaning
# --------------------------------------------------------------------------- #
def clean_data(raw_books: list[dict]) -> pd.DataFrame:
    """Turn the raw scraped dictionaries into a tidy, analysis-ready DataFrame."""
    df = pd.DataFrame(raw_books)
    if df.empty:
        return df

    # 1. Strip stray whitespace/newlines from all text columns.
    text_cols = ["title", "category", "availability", "product_url", "image_url"]
    for col in text_cols:
        df[col] = df[col].astype(str).str.strip()

    # 2. Price: "£51.77" -> 51.77 (remove everything except digits and dot).
    df["price_gbp"] = (
        df["price_raw"]
        .astype(str)
        .apply(lambda value: re.sub(r"[^\d.]", "", value))
        .astype(float)
    )

    # 3. Rating: "Three" -> 3 (unknown values become missing, not a crash).
    df["rating"] = df["rating_raw"].map(RATING_MAP).astype("Int64")

    # 4. Availability: normalise whitespace and add a boolean flag.
    df["availability"] = df["availability"].str.replace(r"\s+", " ", regex=True)
    df["in_stock"] = df["availability"].str.lower().str.contains("in stock")

    # 5. Remove duplicates (same book URL) in case a page was fetched twice.
    before = len(df)
    df = df.drop_duplicates(subset="product_url").reset_index(drop=True)
    if before != len(df):
        print(f"Removed {before - len(df)} duplicate rows.")

    # 6. Keep only the final, cleaned columns in a sensible order.
    return df[
        [
            "title",
            "category",
            "price_gbp",
            "rating",
            "availability",
            "in_stock",
            "product_url",
            "image_url",
        ]
    ]


# --------------------------------------------------------------------------- #
# Main program
# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser(description="Books to Scrape web scraper")
    parser.add_argument("--delay", type=float, default=REQUEST_DELAY,
                        help="seconds to wait between requests (default: 1)")
    parser.add_argument("--output", default=OUTPUT_FILE,
                        help="CSV file name (default: scraped_dataset.csv)")
    parser.add_argument("--max-categories", type=int, default=None,
                        help="only scrape the first N categories (for testing)")
    args = parser.parse_args()

    session = create_session()

    # Step 1: load the home page and discover all categories.
    print("Fetching category list...")
    home = fetch_page(session, BASE_URL, args.delay)
    if home is None:
        print("Could not load the home page. Check your internet connection.")
        return

    categories = get_categories(home)
    if args.max_categories:
        categories = categories[: args.max_categories]
    print(f"Found {len(categories)} categories to scrape.\n")

    # Step 2: scrape every category (with pagination).
    all_books = []
    for index, category in enumerate(categories, start=1):
        print(f"[{index}/{len(categories)}] Category: {category['name']}")
        try:
            all_books.extend(scrape_category(session, category, args.delay))
        except Exception as err:  # safety net so one category can't stop the run
            print(f"  [Unexpected error] {category['name']}: {err}")

    # Step 3: clean the data.
    print(f"\nScraped {len(all_books)} raw records. Cleaning data...")
    df = clean_data(all_books)
    if df.empty:
        print("No data was collected, so no CSV file was written.")
        return

    # Step 4: save to CSV.
    try:
        df.to_csv(args.output, index=False, encoding="utf-8")
        print(f"Saved {len(df)} books to '{args.output}'.")
    except OSError as err:
        print(f"Could not write the CSV file: {err}")
        return

    # Quick summary for the console / screenshots for your submission.
    print("\n--- Dataset preview ---")
    print(df.head())
    print("\n--- Summary ---")
    print(f"Total books      : {len(df)}")
    print(f"Categories       : {df['category'].nunique()}")
    print(f"Average price    : £{df['price_gbp'].mean():.2f}")
    print(f"Average rating   : {df['rating'].mean():.2f} / 5")
    print(f"In stock         : {int(df['in_stock'].sum())}")


if __name__ == "__main__":
    main()

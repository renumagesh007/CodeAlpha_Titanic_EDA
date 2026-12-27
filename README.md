# CodeAlpha_WebScraping

**CodeAlpha Data Analytics Internship – Task 1: Web Scraping**

A Python web scraper that collects the complete book catalogue from [Books to Scrape](https://books.toscrape.com/) – a public sandbox website designed for practising web scraping – cleans the data, and exports it as a structured CSV dataset ready for analysis.

---

## Project Overview

The script visits the home page, discovers every book category, and then walks through each category page by page (pagination) until the last page is reached. For each book it extracts, cleans, and stores the fields below.

| Field          | Description                                   | Cleaning applied                              |
|----------------|-----------------------------------------------|-----------------------------------------------|
| `title`        | Full book title                               | Whitespace stripped                           |
| `category`     | Genre (e.g. Poetry, Mystery, Travel)          | Whitespace stripped                           |
| `price_gbp`    | Book price in British pounds                  | `"£51.77"` → `51.77` (float)                  |
| `rating`       | Customer star rating                          | `"Three"` → `3` (integer 1–5)                 |
| `availability` | Stock text                                    | Extra whitespace/newlines removed             |
| `in_stock`     | Boolean stock flag                            | Derived from availability text                |
| `product_url`  | Link to the book's detail page                | Converted to an absolute URL                  |
| `image_url`    | Link to the cover image                       | Converted to an absolute URL                  |

### Key Features

- **Pagination handling** – follows the "next" button across every page of every category
- **Data cleaning** – type conversion, text normalisation, rating mapping, duplicate removal
- **Error handling** – `try-except` blocks around network requests and parsing; one bad page or book never crashes the run
- **Polite scraping** – custom `User-Agent` header, a delay between requests, request timeouts, and automatic retries with backoff
- **Command-line options** – adjustable delay, output file name, and a quick test mode

---

## Libraries Used

| Library          | Purpose                                      |
|------------------|----------------------------------------------|
| `requests`       | Sending HTTP requests (with retry sessions)  |
| `beautifulsoup4` | Parsing HTML and extracting data             |
| `pandas`         | Cleaning data and exporting to CSV           |
| `re`, `time`, `argparse`, `urllib` | Python standard library helpers |

---

## Project Structure

```
CodeAlpha_WebScraping/
├── web_scraper.py        # Main scraping script
├── scraped_dataset.csv   # Output dataset (generated after running)
├── requirements.txt      # Python dependencies
└── README.md             # Project documentation
```

---

## How to Run

**1. Clone the repository**

```bash
git clone https://github.com/<your-username>/CodeAlpha_WebScraping.git
cd CodeAlpha_WebScraping
```

**2. (Optional) Create a virtual environment**

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Run the scraper**

```bash
python web_scraper.py
```

A full run scrapes roughly 1,000 books and takes a few minutes because of the polite 1-second delay between requests.

### Optional arguments

```bash
python web_scraper.py --max-categories 3     # quick test on the first 3 categories
python web_scraper.py --delay 2              # wait 2 seconds between requests
python web_scraper.py --output my_data.csv   # custom output file name
```

---

## Sample Output

**Console**

```
Fetching category list...
Found 50 categories to scrape.

[1/50] Category: Travel
  Page 1: https://books.toscrape.com/catalogue/category/books/travel_2/index.html
...
Saved 1000 books to 'scraped_dataset.csv'.
```

**`scraped_dataset.csv`** (excerpt – row order depends on category order)

| title                                  | category           | price_gbp | rating | availability | in_stock |
|----------------------------------------|--------------------|-----------|--------|--------------|----------|
| A Light in the Attic                   | Poetry             | 51.77     | 3      | In stock     | True     |
| Tipping the Velvet                     | Historical Fiction | 53.74     | 1      | In stock     | True     |
| Soumission                             | Fiction            | 50.10     | 1      | In stock     | True     |
| Sharp Objects                          | Mystery            | 47.82     | 4      | In stock     | True     |
| Sapiens: A Brief History of Humankind  | History            | 54.23     | 5      | In stock     | True     |

*(The `product_url` and `image_url` columns are omitted here for readability.)*

---

## Ethical Scraping Notice

This project targets **Books to Scrape**, a website created explicitly for scraping practice. When scraping any other website, always check its `robots.txt` and Terms of Service first, keep request rates low, and never collect personal or private data.

---

## Possible Extensions

- Visit each product page to also capture the UPC, description, and number of copies available
- Analyse the dataset with pandas/matplotlib (price distribution, average rating by category)
- Build a dashboard in Power BI or Tableau using the CSV

---

## Author

**Renumagesh P**
B.Tech Computer Science and Business Systems, VSB Engineering College
Data Analytics Intern – CodeAlpha

"""import_posts.py — Import manually collected Facebook post URLs from Excel into SQLite.

Workflow:
    posts.xlsx
        ↓
    import_posts.py
        ↓
    posts table in algerian_cars.db

Each imported post is assigned:
    - post_url (unique, trimmed)
    - topic (from Excel, or None if blank)
    - status = 'pending'
    - error_message = NULL

Duplicate URLs are safely skipped to preserve existing scraped results and state.

Usage:
    python import_posts.py
    python import_posts.py --file path/to/posts.xlsx
    python import_posts.py --db path/to/algerian_cars.db
"""
import argparse
import os
import sys

# Ensure current directory is importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from database import _DEFAULT_DB, get_connection, init_db, insert_post, get_database_summary

DEFAULT_EXCEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "posts.xlsx"
)


def load_posts_from_excel(file_path: str) -> list:
    """Read posts from Excel. Supports openpyxl and pandas.
    Returns a list of dicts: [{'post_url': ..., 'topic': ...}, ...]"""
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"Excel file not found at: {file_path}")

    # Try pandas first, fallback to openpyxl
    try:
        import pandas as pd
        df = pd.read_excel(file_path)

        # Normalize column names (strip whitespace and lower case for matching)
        col_map = {col: str(col).strip().lower() for col in df.columns}
        df = df.rename(columns=col_map)

        if "post_url" not in df.columns:
            raise ValueError(f"Excel file must contain a 'post_url' column. Found: {list(df.columns)}")

        has_topic = "topic" in df.columns

        rows = []
        for _, r in df.iterrows():
            url = str(r["post_url"]).strip() if pd.notna(r["post_url"]) else ""
            topic = str(r["topic"]).strip() if (has_topic and pd.notna(r["topic"])) else None
            if url and url.lower() != "nan":
                rows.append({"post_url": url, "topic": topic})
        return rows

    except ImportError:
        # Fallback to openpyxl directly
        import openpyxl
        wb = openpyxl.load_workbook(file_path, data_only=True)
        sheet = wb.active
        header = [str(cell.value).strip().lower() if cell.value is not None else "" for cell in sheet[1]]

        if "post_url" not in header:
            raise ValueError(f"Excel file must contain a 'post_url' column. Found header: {header}")

        url_idx = header.index("post_url")
        topic_idx = header.index("topic") if "topic" in header else -1

        rows = []
        for row in sheet.iter_rows(min_row=2, values_only=True):
            if not row or len(row) <= url_idx:
                continue
            raw_url = row[url_idx]
            if raw_url is None:
                continue
            url = str(raw_url).strip()
            if not url:
                continue
            topic = None
            if topic_idx != -1 and len(row) > topic_idx and row[topic_idx] is not None:
                topic = str(row[topic_idx]).strip() or None
            rows.append({"post_url": url, "topic": topic})
        return rows


def import_posts(excel_path: str = DEFAULT_EXCEL_PATH, db_path: str = _DEFAULT_DB) -> dict:
    """Import posts from the Excel file into SQLite."""
    print(f"[import] Reading posts from: {excel_path}")
    posts = load_posts_from_excel(excel_path)
    print(f"[import] Found {len(posts)} valid row(s) in Excel.")

    init_db(db_path)
    conn = get_connection(db_path)

    inserted = 0
    duplicates = 0

    for item in posts:
        url = item["post_url"]
        topic = item["topic"]
        is_new = insert_post(conn, post_url=url, topic=topic)
        if is_new:
            inserted += 1
        else:
            duplicates += 1

    conn.commit()
    summary = get_database_summary(conn)
    conn.close()

    print("\n" + "=" * 55)
    print("[import] Import Summary")
    print("=" * 55)
    print(f"  Rows in Excel        : {len(posts)}")
    print(f"  Newly inserted       : {inserted} (status='pending')")
    print(f"  Skipped (duplicates) : {duplicates}")
    print("-" * 55)
    print(f"  Total posts in DB    : {summary['total_posts']}")
    print(f"    - Pending          : {summary['pending']}")
    print(f"    - Scraped          : {summary['scraped']}")
    print(f"    - Failed           : {summary['failed']}")
    print("=" * 55)
    print("\nNext step: run `python start_scraping.py` to scrape comments.")

    return {
        "total_in_excel": len(posts),
        "inserted": inserted,
        "duplicates": duplicates,
        "db_summary": summary,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Import Facebook post URLs from an Excel file into algerian_cars.db"
    )
    parser.add_argument(
        "--file",
        default=DEFAULT_EXCEL_PATH,
        help=f"Path to the Excel file (default: {DEFAULT_EXCEL_PATH})",
    )
    parser.add_argument(
        "--db",
        default=_DEFAULT_DB,
        help=f"Path to the SQLite database (default: {_DEFAULT_DB})",
    )
    args = parser.parse_args()

    try:
        import_posts(excel_path=args.file, db_path=args.db)
    except Exception as exc:
        print(f"[ERROR] Import failed: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

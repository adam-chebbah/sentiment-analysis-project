"""export_comments.py — Export collected comments to CSV for ASTE annotation.

Reads all non-empty comments from the SQLite database and writes them to
`comments.csv` with UTF-8 BOM encoding (utf-8-sig) so that Arabic, Algerian Darija,
French, and mixed Unicode characters display correctly in Excel and annotation tools.

The resulting CSV contains exactly one column:
    comment_text

Usage:
    python export_comments.py
    python export_comments.py --db path/to/algerian_cars.db
    python export_comments.py --out path/to/comments.csv
"""
import argparse
import csv
import os
import sys

# Ensure current directory is importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from database import _DEFAULT_DB, get_connection, init_db, get_all_comments

DEFAULT_OUTPUT_CSV = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "comments.csv"
)


from scraper.comments import clean_comment_text


def export_comments(db_path: str = _DEFAULT_DB, output_path: str = DEFAULT_OUTPUT_CSV) -> int:
    """Export comments from SQLite to comments.csv.

    Returns the number of exported comments.
    """
    init_db(db_path)
    conn = get_connection(db_path)

    rows = get_all_comments(conn)
    conn.close()

    if not rows:
        print("[export] No comments found in the database.")
        print("  Run `python start_scraping.py` first to collect comments.")
        return 0

    print(f"[export] Found {len(rows)} comment(s) to export.")

    exported = 0
    with open(output_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["comment_text"])  # Exactly one column header
        for row in rows:
            text = clean_comment_text(row["comment_text"])
            if text:
                writer.writerow([text])
                exported += 1

    print(f"[export] Successfully exported {exported} comment(s) -> {output_path}")
    print("  Encoding: UTF-8 with BOM (utf-8-sig) — Excel and annotation ready.")
    return exported


def main():
    parser = argparse.ArgumentParser(
        description="Export scraped comments to a single-column UTF-8 BOM CSV file."
    )
    parser.add_argument(
        "--db",
        default=_DEFAULT_DB,
        help=f"Path to SQLite database (default: {_DEFAULT_DB})",
    )
    parser.add_argument(
        "--out",
        default=DEFAULT_OUTPUT_CSV,
        help=f"Output CSV path (default: {DEFAULT_OUTPUT_CSV})",
    )
    args = parser.parse_args()

    export_comments(db_path=args.db, output_path=args.out)


if __name__ == "__main__":
    main()

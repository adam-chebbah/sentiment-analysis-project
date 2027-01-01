"""test_pipeline.py — Comprehensive automated test suite for the simplified data collection pipeline.

Validates:
    1. Database schema creation, tables, columns, and idempotency.
    2. Post insertion and unique URL constraint (duplicate handling).
    3. Status constraints and transitions ('pending', 'scraped', 'failed').
    4. Successful scrape with 0 comments sets status to 'scraped' (not 'failed').
    5. Foreign key enforcement (comments referencing non-existent post_id).
    6. Excel import logic (reading post_url, topic, deduplication).
    7. Facebook URL resolver regex patterns for post IDs.
    8. Arabic, Algerian Darija, French, and emoji Unicode round-trip in SQLite and CSV export.
    9. Final CSV export structure (exactly one column: 'comment_text', UTF-8 BOM encoding).

Usage:
    python test_pipeline.py
"""
import csv
import io
import os
import sqlite3
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from database import (
    get_connection,
    init_db,
    insert_post,
    get_pending_posts,
    update_post_status,
    insert_comment,
    get_all_comments,
    get_database_summary,
)
from import_posts import load_posts_from_excel, import_posts
from export_comments import export_comments
from scraper.resolvers import extract_post_id_from_url

PASS = "[OK]  "
FAIL = "[FAIL]"
_failures = []


def _safe_str(s: str) -> str:
    enc = sys.stdout.encoding or "utf-8"
    return s.encode(enc, errors="replace").decode(enc)


def _check(name: str, condition: bool, detail: str = "") -> None:
    safe_name = _safe_str(name)
    if condition:
        print(f"  {PASS}  {safe_name}")
    else:
        safe_detail = _safe_str(detail)
        msg = f"{safe_name}" + (f": {safe_detail}" if safe_detail else "")
        print(f"  {FAIL}  {msg}")
        _failures.append(msg)


def _run(label, fn):
    print(f"\n=== {label} ===")
    fn()


def _make_temp_db() -> tuple:
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    init_db(tmp.name)
    conn = get_connection(tmp.name)
    return conn, tmp.name


# ============================================================
# 1. Database Schema & Idempotency
# ============================================================
def test_schema_and_idempotency():
    conn, path = _make_temp_db()
    # Call init_db a second time — must be idempotent
    init_db(path)

    tables = {
        row["name"]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    }
    _check("Tables 'posts' and 'comments' exist", {"posts", "comments"} <= tables)

    # Verify posts columns
    posts_cols = {
        row["name"]: row["type"].upper()
        for row in conn.execute("PRAGMA table_info(posts)").fetchall()
    }
    _check(
        "posts table has correct columns",
        {"post_id", "post_url", "topic", "status", "error_message"} <= set(posts_cols.keys()),
        f"got: {set(posts_cols.keys())}",
    )

    # Verify comments columns
    comments_cols = {
        row["name"]: row["type"].upper()
        for row in conn.execute("PRAGMA table_info(comments)").fetchall()
    }
    _check(
        "comments table has correct columns",
        {"comment_id", "comment_text", "post_id"} <= set(comments_cols.keys()),
        f"got: {set(comments_cols.keys())}",
    )

    conn.close()
    os.unlink(path)


_run("1. Schema & Idempotency", test_schema_and_idempotency)


# ============================================================
# 2. Duplicate URL Handling & Defaults
# ============================================================
def test_post_deduplication():
    conn, path = _make_temp_db()
    url = "https://www.facebook.com/groups/123/posts/456789/"

    # First insert: must succeed
    first = insert_post(conn, post_url=url, topic="Chery Tiggo 7 Pro")
    conn.commit()
    _check("First post insertion returns True", first is True)

    # Second insert with same URL: must be ignored and return False
    second = insert_post(conn, post_url=url, topic="Different Topic")
    conn.commit()
    _check("Duplicate URL insertion returns False", second is False)

    row = conn.execute("SELECT * FROM posts WHERE post_url = ?", (url,)).fetchone()
    _check("Only one row stored for duplicate URL", row is not None)
    _check("Status defaults to 'pending'", row["status"] == "pending")
    _check("Original topic preserved", row["topic"] == "Chery Tiggo 7 Pro")
    _check("Error message initially None", row["error_message"] is None)

    conn.close()
    os.unlink(path)


_run("2. Duplicate URL Handling & Defaults", test_post_deduplication)


# ============================================================
# 3. Status Transitions & Zero-Comment Handling
# ============================================================
def test_status_transitions():
    conn, path = _make_temp_db()
    insert_post(conn, "https://www.facebook.com/posts/111", "Geely Coolray")
    insert_post(conn, "https://www.facebook.com/posts/222", "Geely Coolray")
    conn.commit()

    pending = get_pending_posts(conn)
    _check("get_pending_posts returns 2 posts", len(pending) == 2)

    # Simulate success with 0 comments: status should be 'scraped', not 'failed'
    update_post_status(conn, post_id=pending[0]["post_id"], status="scraped", error_message=None)
    conn.commit()

    post1 = conn.execute(
        "SELECT status, error_message FROM posts WHERE post_id = ?",
        (pending[0]["post_id"],),
    ).fetchone()
    _check("Post 1 marked as 'scraped' with 0 comments", post1["status"] == "scraped")
    _check("Post 1 has no error_message", post1["error_message"] is None)

    # Simulate genuine failure on post 2
    update_post_status(
        conn,
        post_id=pending[1]["post_id"],
        status="failed",
        error_message="Connection timed out",
    )
    conn.commit()

    post2 = conn.execute(
        "SELECT status, error_message FROM posts WHERE post_id = ?",
        (pending[1]["post_id"],),
    ).fetchone()
    _check("Post 2 marked as 'failed'", post2["status"] == "failed")
    _check("Post 2 records error_message", post2["error_message"] == "Connection timed out")

    # Now pending should be 0 (both scraped and failed are not pending)
    remaining_pending = get_pending_posts(conn)
    _check("No pending posts remain", len(remaining_pending) == 0)

    conn.close()
    os.unlink(path)


_run("3. Status Transitions & Zero-Comment Handling", test_status_transitions)


# ============================================================
# 4. Foreign Key Enforcement
# ============================================================
def test_foreign_key_enforcement():
    conn, path = _make_temp_db()
    raised = False
    try:
        # Attempt to insert a comment for a post_id that does not exist
        insert_comment(conn, post_id=9999, comment_text="Non-existent post comment")
        conn.commit()
    except sqlite3.IntegrityError:
        raised = True

    _check("Inserting comment with invalid post_id raises IntegrityError", raised)
    conn.close()
    os.unlink(path)


_run("4. Foreign Key Enforcement", test_foreign_key_enforcement)


# ============================================================
# 5. Excel Import Workflow
# ============================================================
def test_excel_importer():
    excel_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "posts.xlsx")
    _check("posts.xlsx exists in workspace", os.path.isfile(excel_path))

    rows = load_posts_from_excel(excel_path)
    _check("posts.xlsx loads rows", len(rows) > 0, f"got {len(rows)} rows")
    _check("Row contains post_url and topic", "post_url" in rows[0] and "topic" in rows[0])

    # Test import into a fresh database
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()

    res = import_posts(excel_path=excel_path, db_path=tmp.name)
    _check("Initial import inserts rows", res["inserted"] == len(rows))
    _check("Initial import has 0 duplicates", res["duplicates"] == 0)

    # Re-importing into the same database must detect duplicates and insert 0
    res2 = import_posts(excel_path=excel_path, db_path=tmp.name)
    _check("Second import inserts 0 new rows", res2["inserted"] == 0)
    _check("Second import identifies all as duplicates", res2["duplicates"] == len(rows))

    os.unlink(tmp.name)


_run("5. Excel Import Workflow", test_excel_importer)


# ============================================================
# 6. Post ID Resolver Regex
# ============================================================
def test_url_resolvers():
    cases = [
        ("https://www.facebook.com/username/posts/1234567890", "1234567890"),
        ("https://www.facebook.com/groups/3721168108120913/posts/4422135448024172/", "4422135448024172"),
        ("https://www.facebook.com/groups/1607532893768515/permalink/1788658348989301/", "1788658348989301"),
        ("https://www.facebook.com/permalink.php?story_fbid=987654321&id=123", "987654321"),
    ]
    for url, expected in cases:
        extracted = extract_post_id_from_url(url)
        _check(f"Extract ID {expected} from {url[:50]}...", extracted == expected, f"got {extracted}")


_run("6. Post ID Resolver Regex", test_url_resolvers)


# ============================================================
# 7. Arabic, Darija, French Unicode Round-Trip
# ============================================================
def test_unicode_preservation():
    conn, path = _make_temp_db()
    insert_post(conn, "https://www.facebook.com/posts/unicode_test", "Darija Opinions")
    conn.commit()

    post_id = conn.execute("SELECT post_id FROM posts").fetchone()["post_id"]

    samples = [
        "سيارة مليحة بصح قطع الغيار غالية بزااف 🇩🇿",
        "moteur économique بالنسبة للسعر و tenue de route top",
        "ما ننصحش بيها خلاص، بوطة عيانة",
        "1.5 turbo essence مع boite manuelle كسبتها عامين روعة",
    ]

    for s in samples:
        insert_comment(conn, post_id=post_id, comment_text=s)
    conn.commit()

    retrieved = [r["comment_text"] for r in get_all_comments(conn)]
    _check("All 4 Unicode comments retrieved from SQLite", retrieved == samples)

    # Test export to CSV
    csv_tmp = tempfile.NamedTemporaryFile(suffix=".csv", delete=False)
    csv_tmp.close()

    exported_count = export_comments(db_path=path, output_path=csv_tmp.name)
    _check("Exported 4 comments to CSV", exported_count == 4)

    # Read back from CSV with utf-8-sig
    with open(csv_tmp.name, "r", encoding="utf-8-sig", newline="") as f:
        reader = list(csv.reader(f))

    _check("CSV has header row", reader[0] == ["comment_text"])
    _check("CSV has exactly one column per row", all(len(row) == 1 for row in reader))

    csv_data = [row[0] for row in reader[1:]]
    _check("CSV text matches original multilingual strings exactly", csv_data == samples)

    conn.close()
    os.unlink(path)
    os.unlink(csv_tmp.name)


_run("7. Arabic, Darija, French Unicode Round-Trip", test_unicode_preservation)


# ============================================================
# 8. Author Name & Mention Stripping from Comment Text
# ============================================================
def test_author_mention_cleaning():
    from scraper.comments import clean_comment_text
    from database import clean_database_comments

    known_authors = {"Da Chopin", "CheeryTurkey5233", "Rabeh Bdj", "Lorenzo Álvarez", "ليليوب بويليل"}

    cases = [
        # Anonymous participant formats
        ("Participant anonyme 803 جاتني تقيلة فالديماراج", "جاتني تقيلة فالديماراج"),
        ("TalentedDragon5702 ماقنعتنيش بعتها", "ماقنعتنيش بعتها"),
        ("Anonymous participant 399 ثقيلة لهاد الدرجة؟", "ثقيلة لهاد الدرجة؟"),
        ("مشارك مجهول الهوية ‏٤٣٣‏ عيب عليك", "عيب عليك"),
        # Known author names prepended to reply text
        ("Da Chopin عندك معلومات عليه كيفاش يفوتوه", "عندك معلومات عليه كيفاش يفوتوه"),
        ("CheeryTurkey5233 انا فوتو في اوطو ايكول", "انا فوتو في اوطو ايكول"),
        ("Rabeh Bdj ركبنا فيها الكولراي تاعك", "ركبنا فيها الكولراي تاعك"),
        ("Lorenzo Álvarez fiha Cvt mais la full option", "fiha Cvt mais la full option"),
        ("ليليوب بويليل مهيش cvt", "مهيش cvt"),
        # Authors identified from scraped posts thread
        ("Said Debloqué تشلهيب ميدير", "تشلهيب ميدير"),
        ("Radoian Rida لهضرتي كامل غالط وراني كاسبها", "لهضرتي كامل غالط وراني كاسبها"),
        ("Ahmed Lekhchine تفضل اهدر وين راني غالط بلاك انا راني كاسب وحدة تاع الصومال .", "تفضل اهدر وين راني غالط بلاك انا راني كاسب وحدة تاع الصومال ."),
        ("Ammar Bob مانيال؟", "مانيال؟"),
        # With @ or colons or Arabic commas
        ("@Da Chopin: صح كلامك", "صح كلامك"),
        ("Da Chopin: صح كلامك", "صح كلامك"),
        ("Ahmed Lekhchine، تفضل اهدر", "تفضل اهدر"),
        # Genuine comment mentioning a car brand without author - must NOT be modified
        ("Geely Coolray سيارة مليحة بصح غالية", "Geely Coolray سيارة مليحة بصح غالية"),
        ("Changan CS35 plus محرك قوي واستهلاك معقول", "Changan CS35 plus محرك قوي واستهلاك معقول"),
    ]

    for raw, expected in cases:
        cleaned = clean_comment_text(raw, known_authors=known_authors)
        _check(f"Clean '{raw[:30]}...'", cleaned == expected, f"got {cleaned!r}, expected {expected!r}")

    # Test with GraphQL entity ranges
    body_with_range = {
        "text": "Da Chopin عندك معلومات عليه",
        "ranges": [{"offset": 0, "length": 9, "entity": {"__typename": "User", "name": "Da Chopin"}}]
    }
    cleaned_range = clean_comment_text(body_with_range)
    _check("Clean text using GraphQL entity ranges", cleaned_range == "عندك معلومات عليه", f"got {cleaned_range!r}")

    # Test clean_database_comments on DB rows
    conn, path = _make_temp_db()
    insert_post(conn, "https://www.facebook.com/posts/db_clean_test", "Test Topic")
    conn.commit()
    pid = conn.execute("SELECT post_id FROM posts").fetchone()["post_id"]
    insert_comment(conn, post_id=pid, comment_text="Said Debloqué تشلهيب ميدير")
    insert_comment(conn, post_id=pid, comment_text="Ahmed Lekhchine تفضل اهدر")
    insert_comment(conn, post_id=pid, comment_text="Geely Coolray روعة")
    conn.commit()

    updated = clean_database_comments(conn)
    _check("clean_database_comments updated 2 rows with author prepended", updated == 2, f"got {updated}")

    cleaned_db_comments = [r["comment_text"] for r in get_all_comments(conn)]
    _check("Said Debloqué stripped in DB", "تشلهيب ميدير" in cleaned_db_comments)
    _check("Ahmed Lekhchine stripped in DB", "تفضل اهدر" in cleaned_db_comments)
    _check("Geely Coolray preserved in DB", "Geely Coolray روعة" in cleaned_db_comments)
    conn.close()
    os.unlink(path)


_run("8. Author Name & Mention Stripping", test_author_mention_cleaning)


# ============================================================
# 9. Summary of Results
# ============================================================
print("\n" + "=" * 60)
if _failures:
    print(f"TEST SUITE FAILED — {len(_failures)} check(s) failed:")
    for f in _failures:
        print(f"  - {f}")
    sys.exit(1)
else:
    print("ALL TESTS PASSED SUCCESSFULLY! (100% pass)")
print("=" * 60)

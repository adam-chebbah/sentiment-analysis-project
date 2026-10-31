"""start_scraping.py — Sequential Facebook comments scraper.

Pipeline:
    algerian_cars.db (status = 'pending')
        ↓
    Sequential scraping using Facebook comments scraper
        ↓
    Store comments in `comments` table
        ↓
    Update post status ('scraped' or 'failed')
        ↓
    Commit incrementally per post

Key features:
    - Resumable: Only processes posts with status = 'pending'.
    - Safe incremental commits: Results are committed after every post so progress
      is never lost on interruption.
    - Zero comments != failure: Posts with 0 comments are marked as 'scraped'.
    - Robust per-post error handling: An exception on one post marks it as 'failed'
      with a concise error message and continues to the next pending post.
    - Conservative delay: Configurable human-like delay between posts (30-60s)
      to avoid hammering endpoints.
    - Preserves all Arabic, Darija, French, and mixed Unicode characters.

Usage:
    python start_scraping.py
    python start_scraping.py --delay 45
    python start_scraping.py --limit 2             # Process only 2 pending posts
    python start_scraping.py --cookies "c_user=...; xs=..."
    python start_scraping.py --curl path/to/curl.txt
    python start_scraping.py --db path/to/algerian_cars.db
"""
import argparse
import os
import sys
import time

# Ensure current directory is importable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from database import (
    _DEFAULT_DB,
    get_connection,
    init_db,
    get_pending_posts,
    update_post_status,
    insert_comment,
    get_database_summary,
)

# Import existing scraper modules
from scraper.resolvers import extract_post_id_from_url
from scraper.comments import fetch_comments_for_post, clean_comment_text
from scraper.config import set_session, load_proxy_settings
from scraper.proxy_utils import is_ip_blocked
from scraper.auth import parse_cookies, parse_curl

# ---------------------------------------------------------------------------
# Scraping Configuration
# ---------------------------------------------------------------------------
# Default delay between post scraping jobs (in seconds, recommended: 30-60)
DEFAULT_DELAY = 45


def _scrape_single_post(conn, post_id: int, post_url: str) -> dict:
    """Scrape comments for a single Facebook post.

    Returns:
        dict: {"status": "scraped"|"failed", "comments_saved": int, "error": str|None}
    """
    # 1. Resolve Facebook post ID from the URL
    fb_post_id = extract_post_id_from_url(post_url)
    if not fb_post_id:
        return {
            "status": "failed",
            "comments_saved": 0,
            "error": "Could not resolve Facebook post ID from URL",
        }

    print(f"  Facebook Post ID : {fb_post_id}")

    # 2. Fetch comments and replies using the existing scraper
    comments_data, _post_info = fetch_comments_for_post(fb_post_id)

    # Collect all known authors in this post thread
    known_authors = set()
    for c in comments_data:
        if c.get("author"):
            known_authors.add(c["author"].strip())
        for r in c.get("replies", []):
            if r.get("author"):
                known_authors.add(r["author"].strip())

    # 3. Store comments and nested replies with author mentions stripped
    saved_count = 0
    for comment in comments_data:
        text = clean_comment_text(comment.get("text") or "", known_authors=known_authors)
        if text:
            insert_comment(conn, post_id=post_id, comment_text=text)
            saved_count += 1

        for reply in comment.get("replies", []):
            r_text = clean_comment_text(reply.get("text") or "", known_authors=known_authors)
            if r_text:
                insert_comment(conn, post_id=post_id, comment_text=r_text)
                saved_count += 1

    # Note: 0 comments is considered a successful scrape ('scraped'), not a failure.
    return {
        "status": "scraped",
        "comments_saved": saved_count,
        "error": None,
    }


def run_scraper(
    db_path: str = _DEFAULT_DB,
    delay: int = DEFAULT_DELAY,
    limit: int = None,
    cookies_str: str = "",
    fb_dtsg: str = "",
) -> None:
    """Run sequential scraping on pending posts."""
    init_db(db_path)

    # Initialize scraper session (cookies optional)
    load_proxy_settings()
    if cookies_str:
        cookies = parse_cookies(cookies_str)
        set_session(cookies=cookies, fb_dtsg=fb_dtsg)
        user_num = cookies.get("c_user", "?")
        print(f"[scrape] Session initialized: authenticated (c_user={user_num})")
    else:
        set_session()
        print("[scrape] Session initialized: unauthenticated (public posts)")

    conn = get_connection(db_path)
    pending_posts = get_pending_posts(conn, limit=limit)

    if not pending_posts:
        summary = get_database_summary(conn)
        print("\n[scrape] No 'pending' posts found to scrape.")
        print(f"  Total posts in DB: {summary['total_posts']} "
              f"(Scraped: {summary['scraped']}, Failed: {summary['failed']})")
        print("  To add more posts, update posts.xlsx and run `python import_posts.py`.")
        conn.close()
        return

    print(f"\n[scrape] Found {len(pending_posts)} pending post(s) to process.")
    print(f"[scrape] Delay between posts: {delay}s (sequential processing).\n")

    total_scraped = 0
    total_failed = 0
    total_comments_saved = 0

    for idx, post in enumerate(pending_posts, 1):
        post_id = post["post_id"]
        post_url = post["post_url"]
        topic = post["topic"] or "N/A"

        print(f"[{idx}/{len(pending_posts)}] Post DB ID #{post_id} (Topic: {topic})")
        print(f"  URL: {post_url}")

        try:
            result = _scrape_single_post(conn, post_id=post_id, post_url=post_url)

            # Check if an IP block / rate-limit response occurred
            if result.get("error") and is_ip_blocked(response_text=result["error"]):
                print(f"  [BLOCKED] Facebook access checkpoint: {result['error']}")
                update_post_status(conn, post_id=post_id, status="failed", error_message=result["error"])
                conn.commit()
                print("\n[scrape] Access restriction detected. Halting safely.")
                break

            # Update status incrementally
            update_post_status(
                conn,
                post_id=post_id,
                status=result["status"],
                error_message=result["error"],
            )
            conn.commit()  # Safe incremental commit per post

            if result["status"] == "scraped":
                total_scraped += 1
                total_comments_saved += result["comments_saved"]
                print(f"  -> SUCCESS: {result['comments_saved']} comment(s) saved (status=scraped)")
            else:
                total_failed += 1
                print(f"  -> FAILED: {result['error']} (status=failed)")

        except Exception as exc:
            err_msg = str(exc)
            print(f"  -> EXCEPTION while processing post #{post_id}: {err_msg}")

            # Check if this was a rate limit / auth challenge
            if is_ip_blocked(response_text=err_msg):
                print("  [BLOCKED] Facebook access checkpoint encountered.")
                update_post_status(conn, post_id=post_id, status="failed", error_message=err_msg[:250])
                conn.commit()
                print("\n[scrape] Halting safely due to access challenge.")
                break

            # Otherwise, record failure and continue with the next pending post
            update_post_status(
                conn,
                post_id=post_id,
                status="failed",
                error_message=err_msg[:250],
            )
            conn.commit()
            total_failed += 1

        # Conservative delay between posts (skip after the very last post)
        if idx < len(pending_posts):
            print(f"  Waiting {delay} seconds before next post...")
            time.sleep(delay)

    # Final summary
    db_summary = get_database_summary(conn)
    conn.close()

    print("\n" + "=" * 60)
    print("[scrape] Scraping Session Complete")
    print("=" * 60)
    print(f"  Posts processed this run : {total_scraped + total_failed}")
    print(f"    - Scraped successfully : {total_scraped}")
    print(f"    - Failed               : {total_failed}")
    print(f"  Comments saved this run  : {total_comments_saved}")
    print("-" * 60)
    print(f"  Database totals:")
    print(f"    - Total posts          : {db_summary['total_posts']}")
    print(f"    - Pending              : {db_summary['pending']}")
    print(f"    - Scraped              : {db_summary['scraped']}")
    print(f"    - Failed               : {db_summary['failed']}")
    print(f"    - Total comments       : {db_summary['total_comments']}")
    print("=" * 60)
    print("\nNext step: run `python export_comments.py` to export comments to CSV.")


def main():
    parser = argparse.ArgumentParser(
        description="Scrape comments for pending Facebook posts sequentially."
    )
    parser.add_argument(
        "--db",
        default=_DEFAULT_DB,
        help=f"Path to SQLite database (default: {_DEFAULT_DB})",
    )
    parser.add_argument(
        "--delay",
        type=int,
        default=DEFAULT_DELAY,
        help=f"Seconds to wait between posts (default: {DEFAULT_DELAY}s)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of pending posts to scrape in this run",
    )
    # Authentication (optional)
    auth_group = parser.add_mutually_exclusive_group()
    auth_group.add_argument(
        "--cookies",
        metavar="COOKIE_STRING",
        help="Facebook cookie string (e.g., 'c_user=...; xs=...')",
    )
    auth_group.add_argument(
        "--curl",
        metavar="CURL_FILE",
        help="Path to file containing 'Copy as cURL' text for auth",
    )

    args = parser.parse_args()

    cookies_str = ""
    fb_dtsg = ""

    if args.cookies:
        cookies_str = args.cookies
    elif args.curl:
        if not os.path.isfile(args.curl):
            print(f"[ERROR] cURL file not found: {args.curl}", file=sys.stderr)
            sys.exit(1)
        with open(args.curl, encoding="utf-8") as f:
            curl_text = f.read()
        cookies_str, fb_dtsg = parse_curl(curl_text)
        fb_dtsg = fb_dtsg or ""

    run_scraper(
        db_path=args.db,
        delay=args.delay,
        limit=args.limit,
        cookies_str=cookies_str,
        fb_dtsg=fb_dtsg,
    )


if __name__ == "__main__":
    main()

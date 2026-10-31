"""database.py — SQLite connection helper and schema initializer for ASTE data collection.

Manages persistent SQLite storage in `algerian_cars.db`.
All tables use CREATE TABLE IF NOT EXISTS so this module is safe to call
on every execution without erasing existing data. Foreign key enforcement is enabled.
"""
import os
import sqlite3
from typing import List, Optional, Tuple

_DEFAULT_DB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "algerian_cars.db")

_DDL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS posts (
    post_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    post_url      TEXT    UNIQUE NOT NULL,
    topic         TEXT,
    status        TEXT    NOT NULL DEFAULT 'pending'
                          CHECK(status IN ('pending', 'scraped', 'failed')),
    error_message TEXT
);

CREATE TABLE IF NOT EXISTS comments (
    comment_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    comment_text  TEXT    NOT NULL,
    post_id       INTEGER NOT NULL,
    FOREIGN KEY (post_id) REFERENCES posts(post_id) ON DELETE CASCADE
);
"""


def get_connection(db_path: str = _DEFAULT_DB) -> sqlite3.Connection:
    """Return an open SQLite connection with foreign keys enabled and
    sqlite3.Row as the row factory for convenient column-name access."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def _migrate_old_schema_if_needed(conn: sqlite3.Connection) -> None:
    """Safely migrate any pre-existing database with the older SerpAPI schema
    (e.g., link_id, url) to the new simplified schema without data loss."""
    # Check if 'posts' table exists and has old column 'link_id'
    cursor = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='posts'"
    )
    if not cursor.fetchone():
        return

    columns = [row["name"] for row in conn.execute("PRAGMA table_info(posts)").fetchall()]
    if "link_id" not in columns:
        return

    print("[database] Migrating existing database from legacy schema...")

    conn.execute("PRAGMA foreign_keys = OFF;")

    # 1. Create temporary new posts table
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS _posts_migrated (
            post_id       INTEGER PRIMARY KEY AUTOINCREMENT,
            post_url      TEXT    UNIQUE NOT NULL,
            topic         TEXT,
            status        TEXT    NOT NULL DEFAULT 'pending'
                                  CHECK(status IN ('pending', 'scraped', 'failed')),
            error_message TEXT
        );
        """
    )

    # 2. Copy posts data: link_id -> post_id, url -> post_url
    conn.execute(
        """
        INSERT OR IGNORE INTO _posts_migrated (post_id, post_url, topic, status, error_message)
        SELECT link_id,
               url,
               NULL,
               CASE
                   WHEN status IN ('pending', 'scraped', 'failed') THEN status
                   WHEN status = 'approved' THEN 'pending'
                   ELSE 'failed'
               END,
               error_message
        FROM posts;
        """
    )

    # 3. Create temporary new comments table
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS _comments_migrated (
            comment_id    INTEGER PRIMARY KEY AUTOINCREMENT,
            comment_text  TEXT    NOT NULL,
            post_id       INTEGER NOT NULL,
            FOREIGN KEY (post_id) REFERENCES _posts_migrated(post_id) ON DELETE CASCADE
        );
        """
    )

    # Check if old comments table exists
    comments_exists = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='comments'"
    ).fetchone()
    if comments_exists:
        conn.execute(
            """
            INSERT INTO _comments_migrated (comment_id, comment_text, post_id)
            SELECT comment_id, comment_text, link_id
            FROM comments;
            """
        )
        conn.execute("DROP TABLE comments;")

    conn.execute("DROP TABLE posts;")
    conn.execute("ALTER TABLE _posts_migrated RENAME TO posts;")
    conn.execute("ALTER TABLE _comments_migrated RENAME TO comments;")

    # Drop obsolete SerpAPI tables if present
    conn.execute("DROP TABLE IF EXISTS search_query_posts;")
    conn.execute("DROP TABLE IF EXISTS search_queries;")

    conn.execute("PRAGMA foreign_keys = ON;")
    conn.commit()
    print("[database] Migration completed successfully.")


def clean_database_comments(conn: sqlite3.Connection, extra_authors: Optional[List[str]] = None) -> int:
    """Clean any existing comments in the database to strip prepended author/recipient names.
    Returns the count of comments updated."""
    from scraper.comments import clean_comment_text

    rows = conn.execute("SELECT comment_id, comment_text FROM comments").fetchall()
    updated_count = 0

    for row in rows:
        cid = row["comment_id"]
        original_text = row["comment_text"]
        cleaned = clean_comment_text(original_text, known_authors=extra_authors)

        if cleaned and cleaned != original_text:
            conn.execute(
                "UPDATE comments SET comment_text = ? WHERE comment_id = ?",
                (cleaned, cid),
            )
            updated_count += 1

    if updated_count > 0:
        conn.commit()

    return updated_count


def init_db(db_path: str = _DEFAULT_DB) -> None:
    """Create all tables if they do not yet exist. Safe to call repeatedly."""
    conn = get_connection(db_path)
    _migrate_old_schema_if_needed(conn)
    conn.executescript(_DDL)
    clean_database_comments(conn)
    conn.commit()
    conn.close()


# ---------------------------------------------------------------------------
# Data access helper functions
# ---------------------------------------------------------------------------

def insert_post(conn: sqlite3.Connection, post_url: str, topic: Optional[str] = None) -> bool:
    """Insert a new post with status 'pending'.
    Returns True if newly inserted, False if post_url already existed (duplicate)."""
    clean_url = post_url.strip()
    clean_topic = topic.strip() if topic else None
    cursor = conn.execute(
        """
        INSERT OR IGNORE INTO posts (post_url, topic, status, error_message)
        VALUES (?, ?, 'pending', NULL)
        """,
        (clean_url, clean_topic),
    )
    return cursor.rowcount > 0


def get_pending_posts(conn: sqlite3.Connection, limit: Optional[int] = None) -> List[sqlite3.Row]:
    """Return all posts with status 'pending', ordered by post_id."""
    query = "SELECT post_id, post_url, topic FROM posts WHERE status = 'pending' ORDER BY post_id ASC"
    if limit is not None and limit > 0:
        query += f" LIMIT {int(limit)}"
    return conn.execute(query).fetchall()


def update_post_status(
    conn: sqlite3.Connection,
    post_id: int,
    status: str,
    error_message: Optional[str] = None,
) -> None:
    """Update status ('scraped' or 'failed') and optional error message for a post."""
    if status not in ("pending", "scraped", "failed"):
        raise ValueError(f"Invalid status: {status!r}. Must be 'pending', 'scraped', or 'failed'.")
    conn.execute(
        "UPDATE posts SET status = ?, error_message = ? WHERE post_id = ?",
        (status, error_message[:250] if error_message else None, post_id),
    )


def insert_comment(conn: sqlite3.Connection, post_id: int, comment_text: str) -> None:
    """Insert a scraped comment associated with post_id."""
    conn.execute(
        "INSERT INTO comments (comment_text, post_id) VALUES (?, ?)",
        (comment_text, post_id),
    )


def get_all_comments(conn: sqlite3.Connection) -> List[sqlite3.Row]:
    """Retrieve all non-empty comments ordered by comment_id."""
    return conn.execute(
        """
        SELECT comment_text
        FROM comments
        WHERE comment_text IS NOT NULL AND TRIM(comment_text) != ''
        ORDER BY comment_id ASC
        """
    ).fetchall()


def get_database_summary(conn: sqlite3.Connection) -> dict:
    """Return counts of posts by status and total comments."""
    total_posts = conn.execute("SELECT COUNT(*) FROM posts").fetchone()[0]
    pending_posts = conn.execute("SELECT COUNT(*) FROM posts WHERE status = 'pending'").fetchone()[0]
    scraped_posts = conn.execute("SELECT COUNT(*) FROM posts WHERE status = 'scraped'").fetchone()[0]
    failed_posts = conn.execute("SELECT COUNT(*) FROM posts WHERE status = 'failed'").fetchone()[0]
    total_comments = conn.execute("SELECT COUNT(*) FROM comments").fetchone()[0]
    return {
        "total_posts": total_posts,
        "pending": pending_posts,
        "scraped": scraped_posts,
        "failed": failed_posts,
        "total_comments": total_comments,
    }


if __name__ == "__main__":
    init_db()
    c = get_connection()
    summary = get_database_summary(c)
    c.close()
    print("[database] Initialized and verified.")
    print(f"  Summary: {summary}")

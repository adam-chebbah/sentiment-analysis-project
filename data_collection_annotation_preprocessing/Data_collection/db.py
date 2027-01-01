"""db.py — Backwards compatibility wrapper forwarding to database.py."""
from database import (
    _DEFAULT_DB,
    get_connection,
    init_db,
    clean_database_comments,
    insert_post,
    get_pending_posts,
    update_post_status,
    insert_comment,
    get_all_comments,
    get_database_summary,
)

__all__ = [
    "_DEFAULT_DB",
    "get_connection",
    "init_db",
    "clean_database_comments",
    "insert_post",
    "get_pending_posts",
    "update_post_status",
    "insert_comment",
    "get_all_comments",
    "get_database_summary",
]

if __name__ == "__main__":
    init_db()

"""Comment and reply scraping with full metadata (author, IDs, reactions)."""
import json

from . import config
from .config import user_id
from .http import fb_json, graphql_post
from .logging_utils import log
from .resolvers import convert_post_id_to_feedback_id

COMMENTS_DOC_ID = "27806180149070312"  # CommentsListComponentsPaginationQuery
REPLIES_DOC_ID = "26570577339199586"   # Depth1CommentsListPaginationQuery


def _author_info(node):
    """Extract author name / id / profile url from a comment or reply node."""
    author = node.get("author") or {}
    name = author.get("name")
    author_id = author.get("id")
    author_url = author.get("url")

    # Check comet_comment_author_name_and_badges_renderer path
    if not name:
        renderer = (node.get("comet_comment_author_name_and_badges_renderer") or {}).get("comment") or {}
        r_author = renderer.get("author") or {}
        name = name or r_author.get("name")
        author_id = author_id or r_author.get("id")
        author_url = author_url or r_author.get("url")

    # Check comet_sections -> content -> comment -> author
    if not name:
        sec_author = (
            (node.get("comet_sections") or {})
            .get("content", {})
            .get("comment", {})
            .get("author") or {}
        )
        name = name or sec_author.get("name")
        author_id = author_id or sec_author.get("id")
        author_url = author_url or sec_author.get("url")

    # Check comet_sections -> actor_photo -> story -> actors
    if not name:
        actors = (
            (node.get("comet_sections") or {})
            .get("actor_photo", {})
            .get("story", {})
            .get("actors") or []
        )
        if actors and isinstance(actors, list) and len(actors) > 0:
            name = name or actors[0].get("name")
            author_id = author_id or actors[0].get("id")
            author_url = author_url or actors[0].get("url")

    return {
        "author": name,
        "author_id": author_id,
        "author_url": author_url,
    }


def _comments_payload(feedback_id, cursor=None):
    return {
        "av": user_id(),
        "__user": user_id(),
        "__a": "1",
        "fb_dtsg": config.FB_DTSG,
        "fb_api_caller_class": "RelayModern",
        "server_timestamps": "true",
        "doc_id": COMMENTS_DOC_ID,
        "variables": json.dumps({
            "commentsAfterCount": -1,
            "commentsAfterCursor": cursor,
            "commentsBeforeCount": None,
            "commentsBeforeCursor": None,
            "commentsIntentToken": None,
            "feedLocation": "POST_PERMALINK_DIALOG",
            "focusCommentID": None,
            "scale": 2,
            "useDefaultActor": False,
            "id": feedback_id,
            "__relay_internal__pv__CometUFICommentAutoTranslationTyperelayprovider": "AUTO_TRANSLATE",
            "__relay_internal__pv__CometUFICommentAvatarStickerAnimatedImagerelayprovider": False,
            "__relay_internal__pv__CometUFICommentActionLinksRewriteEnabledrelayprovider": True,
            "__relay_internal__pv__IsWorkUserrelayprovider": False,
        }),
    }


def _replies_payload(comment_feedback_id, expansion_token):
    return {
        "av": user_id(),
        "__user": user_id(),
        "__a": "1",
        "fb_dtsg": config.FB_DTSG,
        "fb_api_caller_class": "RelayModern",
        "server_timestamps": "true",
        "doc_id": REPLIES_DOC_ID,
        "variables": json.dumps({
            "clientKey": None,
            "expansionToken": expansion_token,
            "feedLocation": "POST_PERMALINK_DIALOG",
            "focusCommentID": None,
            "scale": 2,
            "useDefaultActor": False,
            "id": comment_feedback_id,
            "__relay_internal__pv__CometUFICommentAutoTranslationTyperelayprovider": "AUTO_TRANSLATE",
            "__relay_internal__pv__CometUFICommentAvatarStickerAnimatedImagerelayprovider": False,
            "__relay_internal__pv__CometUFICommentActionLinksRewriteEnabledrelayprovider": True,
            "__relay_internal__pv__IsWorkUserrelayprovider": False,
        }),
    }


import re

DEFAULT_KNOWN_AUTHORS = {
    "Said Debloqué",
    "Ahmed Lekhchine",
    "Radoian Rida",
    "Ammar Bob",
    "Da Chopin",
    "CheeryTurkey5233",
    "Rabeh Bdj",
    "Lorenzo Álvarez",
    "ليليوب بويليل",
}

_ANON_MENTION_PATTERN = re.compile(
    r'^(?:@\s*)?(?:'
    r'Participant(?:\(e\))? anonyme(?: \d+)?|'
    r'Anonymous participant(?: \d+)?|'
    r'مشارك(?:ة)? مجهول(?:ة)? الهوية(?: [^\s]+)?|'
    r'Anonymous[A-Z][a-z]+\d+|'
    r'[A-Z][a-z]+[A-Z][a-z]+\d+'
    r')[:\s\-،\u00a0]+',
    re.IGNORECASE | re.UNICODE,
)


def clean_comment_text(body_or_text, known_authors=None):
    """Strip recipient/author names and mentions prepended to comment text."""
    entities_from_ranges = set()

    if isinstance(body_or_text, dict):
        text = (body_or_text.get("text") or "").strip()
        ranges = (body_or_text.get("ranges") or []) + (body_or_text.get("aggregated_ranges") or [])
        if ranges:
            sorted_ranges = sorted(ranges, key=lambda r: r.get("offset", 0))
            curr_pos = 0
            for r in sorted_ranges:
                offset = r.get("offset", 0)
                length = r.get("length", 0)
                entity = r.get("entity") or {}
                ename = entity.get("name")
                if ename:
                    entities_from_ranges.add(ename.strip())
                if offset <= curr_pos + 1 and length > 0:
                    end = offset + length
                    if end > curr_pos:
                        curr_pos = end
            if curr_pos > 0:
                text = text[curr_pos:].lstrip(": -,\t،\u00a0").strip()
    else:
        text = str(body_or_text or "").strip()

    if not text:
        return ""

    # Assemble all author / entity names to strip
    all_authors = set(DEFAULT_KNOWN_AUTHORS)
    if known_authors:
        all_authors.update(a.strip() for a in known_authors if a and a.strip())
    all_authors.update(entities_from_ranges)

    # Strip known author names prepended to the text
    for author in sorted(all_authors, key=len, reverse=True):
        if not author:
            continue
        while True:
            stripped = False
            for prefix in (f"@{author}", author):
                if text.startswith(prefix):
                    text = text[len(prefix):].lstrip(": -,\t،\u00a0").strip()
                    stripped = True
                    break
            if not stripped:
                break

    # Strip Facebook group anonymous participant pseudonyms
    text = _ANON_MENTION_PATTERN.sub('', text).strip()

    # Strip generic leading @mention
    text = re.sub(r'^@[\w\s.-]+?[:\s\-،\u00a0]+', '', text).strip()

    return text


def _parse_comment(node, known_authors=None):
    """Map a raw comment/reply node into our output shape with clean text."""
    feedback = node.get("feedback") or {}
    author_info = _author_info(node)
    body = node.get("body") or {}
    clean_text = clean_comment_text(body, known_authors=known_authors)

    return {
        "comment_id": node.get("legacy_fbid"),
        **author_info,
        "text": clean_text,
        "reaction_count": feedback.get("reactors", {}).get("count_reduced", "0"),
        "_feedback_id": feedback.get("id"),
        "_expansion_token": (feedback.get("expansion_info") or {}).get("expansion_token"),
    }


def fetch_comments(feedback_id, known_authors=None):
    """Fetch all top-level comments for a feedback ID.

    Returns (comments, post_info) where post_info carries the parent post
    story/media IDs extracted from the first response.
    """
    if known_authors is None:
        known_authors = set()

    results = []
    cursor = None
    post_info = None

    while True:
        r = graphql_post(
            _comments_payload(feedback_id, cursor),
            headers={"x-fb-friendly-name": "CommentsListComponentsPaginationQuery"},
        )
        j = fb_json(r.text)

        node = j.get("data", {}).get("node", {}) or {}
        comments_block = ((node.get("comment_rendering_instance_for_feed_location") or {})
                              .get("comments") or {})
        edges = comments_block.get("edges") or []
        if not edges:
            break

        for e in edges:
            n = e["node"]

            if post_info is None:
                post_info = _extract_post_info(n)

            # Pre-populate author into known_authors so it is available
            author_info = _author_info(n)
            if author_info.get("author"):
                known_authors.add(author_info["author"].strip())
            body = n.get("body") or {}
            for r_range in (body.get("ranges") or []):
                ename = (r_range.get("entity") or {}).get("name")
                if ename:
                    known_authors.add(ename.strip())

            parsed = _parse_comment(n, known_authors=known_authors)
            results.append(parsed)

        cursor = comments_block.get("page_info", {}).get("end_cursor")
        if not cursor:
            break

    return results, post_info


def _extract_post_info(node):
    """Pull parent post story/media IDs out of the first comment response."""
    parent = (node.get("comet_comment_author_name_and_badges_renderer", {})
                  .get("comment", {})
                  .get("parent_post_story", {})) or node.get("parent_post_story", {})
    if not parent:
        return None

    info = {"post_story_id": parent.get("id"), "media_id": None}
    for attachment in parent.get("attachments", []):
        media = attachment.get("media", {})
        if media and media.get("id"):
            info["media_id"] = media.get("id")
            break

    from .extractors import extract_reaction_count, extract_share_count
    reaction_count = extract_reaction_count(parent)
    share_count = extract_share_count(parent)
    if reaction_count:
        info["reaction_count"] = reaction_count
    if share_count:
        info["share_count"] = share_count

    log(f"  Extracted post info: {info}")
    return info


def fetch_replies(comment, known_authors=None):
    """Fetch all replies for a single comment (must contain _feedback_id/_expansion_token)."""
    if known_authors is None:
        known_authors = set()
    if comment.get("author"):
        known_authors.add(comment["author"].strip())

    r = graphql_post(
        _replies_payload(comment["_feedback_id"], comment["_expansion_token"]),
        headers={"x-fb-friendly-name": "Depth1CommentsListPaginationQuery"},
    )
    j = fb_json(r.text)

    edges = (((j.get("data", {}).get("node") or {})
              .get("replies_connection") or {})
             .get("edges") or [])

    replies = []
    # Collect all reply authors and entity mention ranges
    for e in edges:
        n = e["node"]
        author_info = _author_info(n)
        if author_info.get("author"):
            known_authors.add(author_info["author"].strip())
        body = n.get("body") or {}
        for r_range in (body.get("ranges") or []):
            ename = (r_range.get("entity") or {}).get("name")
            if ename:
                known_authors.add(ename.strip())

    for e in edges:
        r_parsed = _parse_comment(e["node"], known_authors=known_authors)
        replies.append(r_parsed)
    return replies


def fetch_comments_for_post(post_id, should_stop=None):
    """Fetch all comments + nested replies for a post ID, ready for saving."""
    feedback_id = convert_post_id_to_feedback_id(post_id)
    log(f"  Fetching comments for post {post_id}...")

    known_authors = set()
    comments, post_info = fetch_comments(feedback_id, known_authors=known_authors)

    raw_thread = []
    for c in comments:
        if should_stop and should_stop():
            log("  Stop requested — returning comments collected so far")
            break

        replies = []
        if c.get("_expansion_token"):
            try:
                replies = fetch_replies(c, known_authors=known_authors)
            except Exception as e:
                log(f"      Failed to fetch replies: {e}")

        raw_thread.append((c, replies))

    # Two-pass cleaning: all authors and entity ranges across comments AND replies are now in known_authors.
    all_data = []
    for c, replies in raw_thread:
        c["text"] = clean_comment_text(c.get("text") or "", known_authors=known_authors)
        log(f"    [author: {c.get('author') or 'Unknown'}] \"{c['text'][:60]}\"")

        for r in replies:
            r["text"] = clean_comment_text(r.get("text") or "", known_authors=known_authors)
            log(f"      [reply by: {r.get('author') or 'Unknown'}] \"{r['text'][:60]}\"")

        all_data.append({k: v for k, v in {**c, "replies": replies}.items()
                         if not k.startswith("_")})

    log(f"  Found {len(all_data)} comments")
    return all_data, post_info

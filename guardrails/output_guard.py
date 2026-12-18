"""Output guardrail: mask personal data and remove links whose domain is not on the allow-list."""
import re
from urllib.parse import urlparse

ALLOWED_DOMAINS = {"zomato.com"}            # a link is kept only if its host is one of these or a subdomain of one

EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
CARD = re.compile(r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)")                # sixteen digits, optionally grouped
PHONE = re.compile(r"(?<!\d)(?:\+?91[ -]?)?(?:\d{10}|\d{5}[ -]\d{5})(?!\d)")  # ten digits, optional +91 or 5+5 grouping
LINK = re.compile(r"https?://[^\s<>\"')\]]+|www\.[^\s<>\"')\]]+|"
                  r"\b(?:[a-z0-9-]+\.)+(?:com|net|org|in|io|co|info|biz|xyz)\b(?:/[^\s<>\"')\]]*)?", re.I)


def _digits(s: str) -> int:
    return sum(c.isdigit() for c in s)


def _mask_card(m: re.Match) -> str:
    return "[card number masked]" if _digits(m.group(0)) == 16 else m.group(0)


def _link_or_removed(m: re.Match) -> str:
    raw = m.group(0)
    url = raw.rstrip(".,;:!?")
    trailing = raw[len(url):]
    host = (urlparse(url if "://" in url else "http://" + url).hostname or "").lower()
    allowed = any(host == d or host.endswith("." + d) for d in ALLOWED_DOMAINS)
    return raw if allowed else "[link removed]" + trailing


def guard_output(text: str) -> str:
    """Mask emails, ten-digit mobile numbers and sixteen-digit card-like numbers; drop non-allow-listed links."""
    text = EMAIL.sub("[email masked]", text)
    text = CARD.sub(_mask_card, text)            # cards before phones so a card is not read as two phone numbers
    text = PHONE.sub("[phone masked]", text)
    return LINK.sub(_link_or_removed, text)
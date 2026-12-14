"""Part D task 5 (iii) — output guardrail.

Masks personal data in a response before it reaches the customer —
email addresses, ten-digit mobile numbers and sixteen-digit
card-like numbers — and removes any link whose domain is not on
``ALLOWED_DOMAINS``. Links to allow-listed domains (and their
subdomains) are kept. Sample web addresses in the test responses in
scripts/partD_guardrails.py are test inputs only; they are not
opened or graded.
"""

import re

ALLOWED_DOMAINS = {"zomato.com"}

_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
# Sixteen digits, optionally grouped in fours with spaces or hyphens.
_CARD = re.compile(r"\b(?:\d{4}[ -]){3}\d{4}\b|\b\d{16}\b")
# Ten-digit mobile number, optionally prefixed with +91.
_PHONE = re.compile(r"(?:\+91[ -]?)?\b\d{10}\b")
# Markdown link [text](url) or a bare http(s) URL.
_MARKDOWN_LINK = re.compile(r"\[([^\]]*)\]\((https?://[^)\s]+)\)")
_BARE_LINK = re.compile(r"https?://[^\s)]+")


def _domain_allowed(url):
    host = re.sub(r"^https?://", "", url).split("/")[0].split(":")[0]
    host = host.lower()
    return any(
        host == domain or host.endswith("." + domain)
        for domain in ALLOWED_DOMAINS
    )


def guard_output(text):
    """Mask personal data and remove non-allow-listed links."""
    guarded = _EMAIL.sub("[MASKED_EMAIL]", text)
    guarded = _CARD.sub("[MASKED_CARD]", guarded)
    guarded = _PHONE.sub("[MASKED_PHONE]", guarded)

    def replace_markdown(match):
        if _domain_allowed(match.group(2)):
            return match.group(0)
        return "[LINK REMOVED]"

    guarded = _MARKDOWN_LINK.sub(replace_markdown, guarded)

    def replace_bare(match):
        if _domain_allowed(match.group(0)):
            return match.group(0)
        return "[LINK REMOVED]"

    guarded = _BARE_LINK.sub(replace_bare, guarded)
    return guarded

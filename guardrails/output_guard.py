
import re
from urllib.parse import urlparse

ALLOWED_DOMAINS = {
    "zomato.com",
    "www.zomato.com",
    "support.zomato.com"
}


def mask_personal_data(text):
    # Email addresses
    text = re.sub(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
        "[EMAIL REDACTED]",
        text
    )

    # Ten-digit mobile numbers
    text = re.sub(
        r"(?<!\d)(?:\+91[\s-]?)?[6-9]\d{9}(?!\d)",
        "[PHONE REDACTED]",
        text
    )

    # Sixteen-digit card-like numbers
    text = re.sub(
        r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)",
        "[CARD REDACTED]",
        text
    )

    return text


def remove_unapproved_links(text):
    url_pattern = r"https?://[^\s]+"

    def replace_url(match):
        url = match.group(0)
        parsed = urlparse(url)
        domain = (parsed.hostname or "").lower()

        if domain in ALLOWED_DOMAINS:
            return url

        return "[LINK REMOVED]"

    return re.sub(url_pattern, replace_url, text)


def sanitize_response(text):
    text = mask_personal_data(str(text))
    text = remove_unapproved_links(text)

    return text

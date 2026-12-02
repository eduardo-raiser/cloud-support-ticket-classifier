"""Ticket text sanitisation.

Support tickets routinely contain customer PII (emails, IP addresses, project
numbers). We mask those *before* any text reaches a model, a log file or a
vocabulary snapshot, while deliberately preserving the technical signal that
drives classification: HTTP status codes, gRPC/GCP status enums
(``RESOURCE_EXHAUSTED``), Kubernetes reasons (``CrashLoopBackOff``), exception
names and so on.

Masks
-----
``[EMAIL]``            personal / corporate e-mail addresses
``[SERVICE_ACCOUNT]``  ``*@*.gserviceaccount.com`` (kept distinct: it is a strong IAM signal
                       and is not personal data, but it embeds project IDs / numbers)
``[PROJECT_NUMBER]``   12-digit GCP project numbers, incl. ``projects/<n>/...`` paths
``[IP_ADDRESS]``       IPv4 and IPv6 addresses (CIDR suffix such as ``/24`` is kept)
"""

from __future__ import annotations

import ipaddress
import re

EMAIL_MASK = "[EMAIL]"
SERVICE_ACCOUNT_MASK = "[SERVICE_ACCOUNT]"
PROJECT_NUMBER_MASK = "[PROJECT_NUMBER]"
IP_MASK = "[IP_ADDRESS]"

# Service-account e-mails first: they are e-mail shaped but should keep an IAM signal.
_SERVICE_ACCOUNT_RE = re.compile(
    r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]*gserviceaccount\.com", re.IGNORECASE
)
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}")

# projects/123456789012/... resource paths, "project number: 1234...", "project_number=1234..."
_PROJECTS_PATH_RE = re.compile(r"(?<=projects/)\d{6,}")
_PROJECT_NUMBER_LABEL_RE = re.compile(
    r"(?i)(project[\s_\-]?(?:number|num|no\.?)\s*[:=#]?\s*)\d{6,}"
)
# Bare 12-digit numbers (GCP project numbers). \b keeps 13-digit epoch-millis and
# 16-19 digit job/endpoint IDs untouched.
_BARE_PROJECT_NUMBER_RE = re.compile(r"(?<![\d.])\d{12}(?!\d)(?!\.\d)")

_OCTET = r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
_IPV4_RE = re.compile(rf"(?<![\d.]){_OCTET}(?:\.{_OCTET}){{3}}(?![\d])(?!\.\d)")
# Candidate IPv6 tokens are validated with the stdlib so timestamps like 10:42:17 or
# MAC addresses are never mistaken for IPv6.
_IPV6_CANDIDATE_RE = re.compile(r"(?<![\w:.])[0-9A-Fa-f:]{2,39}(?:%\w+)?(?![\w:])(?!\.\w)")

_SPACES_RE = re.compile(r"[ \t]+")
_BLANK_LINES_RE = re.compile(r"\n{3,}")


def _mask_ipv6(match: re.Match[str]) -> str:
    token = match.group(0)
    if token.count(":") < 2 or not any(c in "0123456789abcdefABCDEF" for c in token):
        return token
    try:
        ipaddress.IPv6Address(token.split("%")[0])
    except ValueError:
        return token
    return IP_MASK


def sanitize(text: str) -> str:
    """Mask PII in ``text`` while preserving technical error codes."""
    if not text:
        return ""
    out = _SERVICE_ACCOUNT_RE.sub(SERVICE_ACCOUNT_MASK, text)
    out = _EMAIL_RE.sub(EMAIL_MASK, out)
    out = _PROJECTS_PATH_RE.sub(PROJECT_NUMBER_MASK, out)
    out = _PROJECT_NUMBER_LABEL_RE.sub(rf"\g<1>{PROJECT_NUMBER_MASK}", out)
    out = _BARE_PROJECT_NUMBER_RE.sub(PROJECT_NUMBER_MASK, out)
    out = _IPV4_RE.sub(IP_MASK, out)
    out = _IPV6_CANDIDATE_RE.sub(_mask_ipv6, out)
    out = _SPACES_RE.sub(" ", out)
    out = _BLANK_LINES_RE.sub("\n\n", out)
    return out.strip()


# Tokens: lower-cased identifiers. Underscores are kept so RESOURCE_EXHAUSTED and
# CrashLoopBackOff survive as single tokens; bare numbers are dropped (IDs are
# unbounded and would make every ticket look "out of vocabulary").
TOKEN_PATTERN = r"[a-z][a-z0-9_]+"
_TOKEN_RE = re.compile(TOKEN_PATTERN)


def tokenize(text: str) -> list[str]:
    """Lower-case word tokenisation shared by TF-IDF and the OOV drift metric."""
    return _TOKEN_RE.findall(text.lower())


def build_ticket_text(subject: str, body: str) -> str:
    """Combine subject + body into the single sanitised string the models consume."""
    return sanitize(f"{subject}\n{body}")

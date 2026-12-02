"""Domain-label extraction: raw text -> domain label + public suffix (spec stories 7-13).

This is the only path from raw text to model input. The dataset build and the demo
both call `extract_domain_label`, so they can't drift apart.
"""

import re
from dataclasses import dataclass

import tldextract

# The public suffix list bundled with tldextract, never fetched at run time, so the
# same input always extracts the same way. Private suffixes (blogspot.com, ...) are
# off: only registry-controlled suffixes count.
_extract = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)

# The character-level models' alphabet (Q11): a-z, 0-9 and hyphen, 1-63 characters
# (the DNS limit for one label). Anything else has no usable domain label.
_VALID_LABEL = re.compile(r"[a-z0-9-]{1,63}")


@dataclass(frozen=True)
class ExtractedDomain:
    domain_label: str
    public_suffix: str


def extract_domain_label(raw: str) -> ExtractedDomain | None:
    """Reduce any domain, hostname or URL to its domain label.

    Returns None when there is no usable label: no public suffix, an IP address,
    or characters outside a-z 0-9 -.
    """
    parts = _extract(raw.strip().lower())
    label = _to_punycode(parts.domain)
    if not parts.suffix or label is None or not _VALID_LABEL.fullmatch(label):
        return None
    return ExtractedDomain(domain_label=label, public_suffix=parts.suffix)


def _to_punycode(label: str) -> str | None:
    """`bücher` -> `xn--bcher-kva`, the form DNS (and UMUDGA/Tranco) uses. None if not encodable."""
    if label.isascii():
        return label
    try:
        return label.encode("idna").decode("ascii")
    except UnicodeError:
        return None

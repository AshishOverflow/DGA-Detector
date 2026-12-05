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
    or characters outside a-z 0-9 -. `why_no_domain_label` says which.
    """
    extracted, _ = _extract_or_explain(raw)
    return extracted


def why_no_domain_label(raw: str) -> str | None:
    """Why `raw` has no usable domain label, in plain words for a person; None if it has one (story 68)."""
    _, reason = _extract_or_explain(raw)
    return reason


def _extract_or_explain(raw: str) -> tuple[ExtractedDomain | None, str | None]:
    """The one extraction decision: the domain label, or the reason there is none."""
    text = raw.strip().lower()
    if not text:
        return None, "The input is empty."
    parts = _extract(text)
    if parts.ipv4 or parts.ipv6:
        return None, "It is an IP address, not a domain: there is no domain label to classify."
    if not parts.suffix:
        return None, "It has no public suffix (like .com or .co.uk), so there is no domain label to classify."
    if not parts.domain:
        return None, f"`{parts.suffix}` is only a public suffix: there is no domain label in front of it."
    label = _to_punycode(parts.domain)
    if label is None or not _VALID_LABEL.fullmatch(label):
        return None, (
            f"The domain label `{parts.domain}` is not usable: it must be 1-63 characters "
            "from a-z, 0-9 and hyphen."
        )
    return ExtractedDomain(domain_label=label, public_suffix=parts.suffix), None


def _to_punycode(label: str) -> str | None:
    """`bücher` -> `xn--bcher-kva`, the form DNS (and UMUDGA/Tranco) uses. None if not encodable."""
    if label.isascii():
        return label
    try:
        return label.encode("idna").decode("ascii")
    except UnicodeError:
        return None

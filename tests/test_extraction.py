"""Domain-label extraction: the only path from raw text to model input (spec stories 7-13)."""

import pytest

from dga.extraction import extract_domain_label, why_no_domain_label


def test_multi_part_suffix_keeps_the_label_not_the_suffix():
    extracted = extract_domain_label("amazon.co.uk")

    assert extracted.domain_label == "amazon"
    assert extracted.public_suffix == "co.uk"


@pytest.mark.parametrize(
    ("raw", "label", "suffix"),
    [
        ("x7f9kq2.malware-cdn.co.uk", "malware-cdn", "co.uk"),
        ("https://www.example.com:8443/login?next=/home#top", "example", "com"),
        ("http://user@shop.example.org/", "example", "org"),
        ("Google.COM", "google", "com"),
        ("  WWW.GOOGLE.COM.  ", "google", "com"),
    ],
)
def test_subdomains_urls_and_case_reduce_to_the_lowercase_label(raw, label, suffix):
    extracted = extract_domain_label(raw)

    assert (extracted.domain_label, extracted.public_suffix) == (label, suffix)


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "   ",
        "localhost",  # no public suffix
        "192.168.1.1",  # IP address
        "co.uk",  # a public suffix on its own
        "https://",  # scheme only
        "not a domain.com",  # space inside the label
        "under_score.com",  # outside the a-z 0-9 - alphabet (Q11)
        "a" * 64 + ".com",  # a DNS label is at most 63 characters
    ],
)
def test_input_with_no_usable_domain_label_returns_none(raw):
    assert extract_domain_label(raw) is None


def test_unicode_domains_become_their_punycode_label():
    extracted = extract_domain_label("https://www.Bücher.de/")

    assert (extracted.domain_label, extracted.public_suffix) == ("xn--bcher-kva", "de")


@pytest.mark.parametrize(
    ("raw", "says"),
    [
        ("", "empty"),
        ("   ", "empty"),
        ("!!!@@@", "no public suffix"),
        ("localhost", "no public suffix"),
        ("192.168.0.1:80", "IP address"),
        ("http://[2001:db8::1]:80/", "IP address"),
        ("co.uk", "only a public suffix"),
        ("under_score.com", "a-z, 0-9"),
        ("a" * 64 + ".com", "63"),
    ],
)
def test_input_with_no_domain_label_says_why_in_plain_words(raw, says):
    assert says in why_no_domain_label(raw)


@pytest.mark.parametrize("raw", ["amazon.co.uk", "https://x7f9kq2.malware-cdn.co.uk/path", "https://www.Bücher.de/"])
def test_input_with_a_domain_label_needs_no_explanation(raw):
    assert why_no_domain_label(raw) is None

"""Hand-crafted lexical features for phishing URL detection.

Feature set follows Ma et al. (2009) in spirit: everything is computed from the
URL string alone, with no network lookup, no WHOIS and no page content.
URL parsing follows RFC 3986 component structure (scheme://userinfo@host:port/path?query#fragment).
"""
from __future__ import annotations

import math
import re
from collections import Counter

# --- regexes -----------------------------------------------------------------
IPV4_RE = re.compile(r"^\d{1,3}(?:\.\d{1,3}){3}$")
HEXHOST_RE = re.compile(r"^0x[0-9a-f]+$", re.I)
SCHEME_RE = re.compile(r"^[a-z][a-z0-9+.\-]*://", re.I)

SUSPICIOUS_WORDS = (
    "login", "signin", "log-in", "sign-in", "verify", "verification", "account",
    "secure", "security", "update", "confirm", "password", "credential", "bank",
    "paypal", "webscr", "ebayisapi", "billing", "invoice", "support", "recover",
    "unlock", "suspend", "wallet", "authenticate", "session", "live", "free",
)

SENSITIVE_BRANDS = (
    "paypal", "apple", "microsoft", "google", "amazon", "facebook", "netflix",
    "whatsapp", "instagram", "outlook", "office365", "dhl", "fedex", "chase",
    "wellsfargo", "bankofamerica", "icloud", "steam", "binance", "coinbase",
)

# Free hosting / URL-shortener style domains often abused for phishing.
SHORTENER_HOSTS = (
    "bit.ly", "tinyurl.com", "goo.gl", "t.co", "ow.ly", "is.gd", "buff.ly",
    "cutt.ly", "rb.gy", "shorturl.at", "rebrand.ly",
)

# A long tail of ccTLDs/gTLDs that are cheap or free and over-represented in abuse feeds.
RISKY_TLDS = (
    "tk", "ml", "ga", "cf", "gq", "xyz", "top", "work", "click", "link", "icu",
    "buzz", "rest", "fit", "loan", "men", "date", "racing", "download", "stream",
    "zip", "mov", "cam", "surf", "quest", "cyou", "sbs", "lol",
)


def shannon_entropy(s: str) -> float:
    """Shannon entropy (bits/char) of a string. Random-looking hosts score high."""
    if not s:
        return 0.0
    counts = Counter(s)
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def split_url(url: str) -> dict:
    """Split a URL into RFC 3986-ish components, tolerating missing scheme."""
    u = url.strip()
    m = SCHEME_RE.match(u)
    if m:
        scheme = m.group(0)[:-3].lower()
        rest = u[m.end():]
    else:
        scheme = ""
        rest = u

    # fragment, then query
    rest, _, fragment = rest.partition("#")
    authority_path, _, query = rest.partition("?")

    # authority ends at first '/'
    if "/" in authority_path:
        authority, path = authority_path.split("/", 1)
        path = "/" + path
    else:
        authority, path = authority_path, ""

    # userinfo@host:port
    userinfo = ""
    if "@" in authority:
        userinfo, _, authority = authority.rpartition("@")

    port = ""
    host = authority
    # ignore ':' inside bracketed IPv6
    if not host.startswith("[") and ":" in host:
        host, _, port = host.rpartition(":")

    return {
        "scheme": scheme, "userinfo": userinfo, "host": host.lower(),
        "port": port, "path": path, "query": query, "fragment": fragment,
    }


def _registrable_parts(host: str) -> tuple[str, int]:
    """Return (tld, number_of_subdomain_labels). Naive: no public-suffix list.

    We treat the last label as the TLD and count labels before the
    second-level domain as subdomains, which matches how the proposal's
    `NoOfSubDomain` style features are usually defined.
    """
    if not host or IPV4_RE.match(host):
        return "", 0
    labels = [l for l in host.split(".") if l]
    if len(labels) < 2:
        return "", 0
    tld = labels[-1]
    n_sub = max(0, len(labels) - 2)
    return tld, n_sub


# Order matters: this is the canonical feature order used everywhere.
FEATURE_NAMES = [
    "url_length", "host_length", "path_length", "query_length",
    "n_dots", "n_hyphens", "n_digits", "n_at", "n_double_slash",
    "n_slashes", "n_question", "n_equals", "n_ampersand", "n_underscore",
    "n_percent", "n_special",
    "digit_ratio", "letter_ratio", "special_ratio",
    "is_ip_host", "n_subdomains", "is_https", "has_port", "has_userinfo",
    "host_entropy", "path_entropy", "host_digit_ratio", "host_hyphens",
    "tld_length", "risky_tld", "is_shortener", "has_punycode",
    "n_suspicious_words", "has_brand_in_path", "brand_outside_domain",
    "longest_token", "n_tokens", "has_hex_host", "has_double_extension",
    "has_path",
]


def extract_features(url: str) -> list[float]:
    """Return the feature vector for one URL, in FEATURE_NAMES order."""
    p = split_url(url)
    host, path, query = p["host"], p["path"], p["query"]
    full = url.strip()
    low = full.lower()

    n = max(1, len(full))
    n_digits = sum(c.isdigit() for c in full)
    n_letters = sum(c.isalpha() for c in full)
    n_special = sum((not c.isalnum()) for c in full)

    tld, n_sub = _registrable_parts(host)
    host_digits = sum(c.isdigit() for c in host)

    # '//' occurring after the scheme separator is a known redirect trick
    body = full[len(p["scheme"]) + 3:] if p["scheme"] else full
    n_double_slash = body.count("//")

    tokens = re.split(r"[^A-Za-z0-9]+", low)
    tokens = [t for t in tokens if t]

    path_query = (path + "?" + query).lower()
    domain_part = host.lower()

    n_susp = sum(1 for w in SUSPICIOUS_WORDS if w in low)
    brand_in_path = any(b in path_query for b in SENSITIVE_BRANDS)
    # A brand name that appears anywhere EXCEPT the registrable domain is a
    # classic impersonation signal, e.g. paypal.com.security-check.tk/login
    brand_outside = any(
        (b in low) and (b not in ".".join(domain_part.split(".")[-2:]))
        for b in SENSITIVE_BRANDS
    )

    return [
        float(len(full)),                                   # url_length
        float(len(host)),                                   # host_length
        float(len(path)),                                   # path_length
        float(len(query)),                                  # query_length
        float(full.count(".")),                             # n_dots
        float(full.count("-")),                             # n_hyphens
        float(n_digits),                                    # n_digits
        float(full.count("@")),                             # n_at
        float(n_double_slash),                              # n_double_slash
        float(body.count("/")),                             # n_slashes
        float(full.count("?")),                             # n_question
        float(full.count("=")),                             # n_equals
        float(full.count("&")),                             # n_ampersand
        float(full.count("_")),                             # n_underscore
        float(full.count("%")),                             # n_percent
        float(n_special),                                   # n_special
        n_digits / n,                                       # digit_ratio
        n_letters / n,                                      # letter_ratio
        n_special / n,                                      # special_ratio
        float(bool(IPV4_RE.match(host))),                   # is_ip_host
        float(n_sub),                                       # n_subdomains
        float(p["scheme"] == "https"),                      # is_https
        float(bool(p["port"])),                             # has_port
        float(bool(p["userinfo"])),                         # has_userinfo
        shannon_entropy(host),                              # host_entropy
        shannon_entropy(path),                              # path_entropy
        host_digits / max(1, len(host)),                    # host_digit_ratio
        float(host.count("-")),                             # host_hyphens
        float(len(tld)),                                    # tld_length
        float(tld in RISKY_TLDS),                           # risky_tld
        float(any(host == s or host.endswith("." + s) for s in SHORTENER_HOSTS)),
        float("xn--" in host),                              # has_punycode
        float(n_susp),                                      # n_suspicious_words
        float(brand_in_path),                               # has_brand_in_path
        float(brand_outside),                               # brand_outside_domain
        float(max((len(t) for t in tokens), default=0)),    # longest_token
        float(len(tokens)),                                 # n_tokens
        float(bool(HEXHOST_RE.match(host))),                # has_hex_host
        float(bool(re.search(r"\.(php|html|htm|asp|aspx|jsp)\b.*\.(php|html|exe|zip|scr)\b", low))),
        float(bool(path) and path != "/"),                  # has_path
    ]


def extract_matrix(urls) -> "np.ndarray":
    import numpy as np
    return np.asarray([extract_features(u) for u in urls], dtype=np.float64)


assert len(FEATURE_NAMES) == len(extract_features("https://www.example.com/a?b=1")), \
    "FEATURE_NAMES is out of sync with extract_features()"

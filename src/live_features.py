"""
Live feature extraction for the Django demo (webapp/).

Reproduces, from a single pasted URL, the raw columns of the Hannousse & Yahiouche
dataset that the no-reputation model (notebooks/04_classification_phishing.ipynb,
Section 11) needs -- every column except google_index / page_rank / web_traffic.
The ablation already showed the model barely needs those three, and they can't be
computed live anyway: Google's PageRank API and the Alexa web-traffic-rank API the
original dataset relied on are both long discontinued.

This is a best-effort reimplementation from the dataset's column names and observed
value ranges, not the original paper's own crawler source. A handful of features are
documented approximations below (statistical_report, ratio_extErrors, ratio_extRedirection,
and the "rare = 1" convention assumed for whois_registered_domain / dns_record) --
good enough for a demo, not a claim of matching the paper's exact methodology.
"""

from __future__ import annotations

import ipaddress
import re
import socket
from datetime import datetime
from urllib.parse import urlsplit

import requests
import tldextract
import whois as whois_lib
from bs4 import BeautifulSoup

from src.preprocess import ZERO_VARIANCE_COLS

USER_AGENT = "Mozilla/5.0 (compatible; PhishingDetectorDemo/1.0; +student project)"
REQUEST_TIMEOUT = 6
MAX_RESPONSE_BYTES = 2_000_000  # cap how much page body we'll ever read, so a malicious/huge page can't DoS the server
RDAP_BOOTSTRAP_URL = "https://data.iana.org/rdap/dns.json"

_rdap_bootstrap_cache = None  # {tld: rdap_base_url}, fetched once per process


class UnsafeTargetError(Exception):
    """Raised when a hostname resolves to a private/loopback/link-local address.

    This app makes a server-side HTTP request to whatever URL a visitor pastes in --
    a classic SSRF pattern. Without this check, someone could point it at
    http://169.254.169.254/ (cloud metadata), http://localhost:5432/, or another
    internal address and use this demo as a probe into the server's own network."""


def _assert_safe_host(hostname: str) -> None:
    try:
        infos = socket.getaddrinfo(hostname, None)
    except socket.gaierror:
        return  # DNS failure is handled separately by the caller; nothing to block here
    for family, _, _, _, sockaddr in infos:
        ip = ipaddress.ip_address(sockaddr[0])
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_reserved
            or ip.is_multicast
        ):
            raise UnsafeTargetError(
                f"{hostname} resolves to {ip}, a private/internal address"
            )


def _ptr_verified_allowlist_domain(hostname: str):
    """If `hostname` is a raw IP, reverse-resolve it (PTR) and forward-confirm the
    result actually points back to that IP -- forward-confirmed reverse DNS (FCrDNS),
    the same technique mail servers use to validate a sending IP, rather than trusting
    an unconfirmed/stale PTR record. Returns the confirmed hostname's registered
    domain ONLY if that domain is already on detector.allowlist's vetted list.

    This is deliberately NOT "any IP with a valid PTR is fine": a phishing site on a
    rented VPS gets a PTR for the *hosting provider* (e.g. ec2-...-amazonaws.com), and
    trusting that would make rented infrastructure look more legitimate than today's
    "raw IP = suspicious" default -- a real regression, not an improvement. Gating on
    the allowlist means this only ever recognizes MORE of an org's own IPs (any
    Google/Cloudflare/GitHub address, not just the handful hardcoded in
    allowlist.py), never a new, unvetted organization."""
    try:
        ipaddress.ip_address(hostname)
    except ValueError:
        return None  # not an IP at all -- nothing to do, normal domain path applies

    try:
        ptr_hostname, _, _ = socket.gethostbyaddr(hostname)
        forward_ips = {info[4][0] for info in socket.getaddrinfo(ptr_hostname, None)}
        if hostname not in forward_ips:
            return None  # PTR doesn't forward-confirm -- could be stale or spoofed
        registered = tldextract.extract(ptr_hostname).top_domain_under_public_suffix
    except (socket.herror, socket.gaierror, OSError):
        return None

    from detector.allowlist import is_allowlisted  # local import: src/ -> detector/ only for this one narrow check

    return registered if registered and is_allowlisted(registered) else None


SHORTENERS = {
    "bit.ly",
    "tinyurl.com",
    "t.co",
    "goo.gl",
    "ow.ly",
    "is.gd",
    "buff.ly",
    "adf.ly",
    "bl.ink",
    "lnkd.in",
    "rebrand.ly",
    "cutt.ly",
    "shorturl.at",
}
SUSPICIOUS_TLDS = {
    "tk",
    "ml",
    "ga",
    "cf",
    "gq",
    "xyz",
    "top",
    "work",
    "click",
    "link",
    "icu",
    "live",
    "info",
    "club",
    "pw",
    "cc",
}
BRANDS = [
    "paypal",
    "apple",
    "google",
    "microsoft",
    "amazon",
    "facebook",
    "instagram",
    "netflix",
    "bankofamerica",
    "wellsfargo",
    "chase",
    "dhl",
    "fedex",
    "ups",
    "irs",
    "outlook",
    "office365",
    "icloud",
    "whatsapp",
    "linkedin",
    "ebay",
    "alibaba",
    "americanexpress",
    "visa",
    "mastercard",
    "dropbox",
    "adobe",
    "steam",
    "coinbase",
    "binance",
    "blockchain",
    "bitcoin",
    "yahoo",
    "wordpress",
]
PHISH_HINT_WORDS = [
    "login",
    "signin",
    "sign-in",
    "secure",
    "account",
    "update",
    "confirm",
    "verify",
    "banking",
    "security",
    "suspend",
    "webscr",
    "password",
    "billing",
    "support",
    "service",
    "ebayisapi",
    "recover",
    "unlock",
]


def _words(s: str) -> list:
    return [w for w in re.split(r"[^a-zA-Z0-9]+", s) if w]


def _word_stats(s: str):
    words = _words(s)
    if not words:
        return 0, 0, 0, 0.0
    lengths = [len(w) for w in words]
    return len(words), min(lengths), max(lengths), sum(lengths) / len(lengths)


def _char_repeat(s: str) -> int:
    best = run = 1 if s else 0
    for i in range(1, len(s)):
        run = run + 1 if s[i] == s[i - 1] else 1
        best = max(best, run)
    return best


def _registered_domain(url_or_href: str, fallback_host: str) -> str:
    ext = tldextract.extract(
        url_or_href if "://" in url_or_href else f"http://{fallback_host}{url_or_href}"
    )
    return ext.top_domain_under_public_suffix or fallback_host


def _is_internal(href: str, hostname: str, registered_domain: str) -> bool:
    if (
        not href
        or href.startswith("#")
        or href.lower().startswith(("javascript:", "mailto:", "tel:"))
    ):
        return True
    return _registered_domain(href, hostname) == registered_domain


def _fetch(url: str):
    """GET the URL once; return (html_text_or_empty, nb_redirection, nb_external_redirection, final_url).

    Guards against SSRF (refuses private/loopback/link-local targets, re-checked after
    every redirect hop since a redirect could point somewhere the original host didn't)
    and against oversized bodies (reads at most MAX_RESPONSE_BYTES).

    A non-2xx final response (429 rate-limited, 403 blocked, 404, 500, ...) discards the
    body: a bot-detection checkpoint or error page is not the real site's content, and
    scoring its (often tiny, single-link, off-domain) HTML as if it were the real page
    is actively misleading -- e.g. a Vercel/Cloudflare "prove you're human" interstitial
    has ~1 link pointing at the security vendor's own domain, which reads as 100%
    external hyperlinks and torpedoes ratio_extHyperlinks for a page that was never
    actually seen. Redirect bookkeeping (nb_redirection, nb_external_redirection) and
    final_url are still returned either way -- those describe real navigation that
    happened regardless of whether the last hop succeeded."""
    try:
        _assert_safe_host(urlsplit(url).hostname or "")
        resp = requests.get(
            url,
            headers={"User-Agent": USER_AGENT},
            timeout=REQUEST_TIMEOUT,
            allow_redirects=True,
            stream=True,
        )
        for h in resp.history + [resp]:
            _assert_safe_host(urlsplit(h.url).hostname or "")
        if 200 <= resp.status_code < 300:
            raw = resp.raw.read(MAX_RESPONSE_BYTES + 1, decode_content=True)
            html = raw[:MAX_RESPONSE_BYTES].decode(
                resp.encoding or "utf-8", errors="replace"
            )
        else:
            html = ""
    except (requests.RequestException, UnsafeTargetError):
        return "", 0, 0, url

    history = resp.history
    start_domain = tldextract.extract(url).top_domain_under_public_suffix
    nb_ext_redir = 0
    for h in history:
        if tldextract.extract(h.url).top_domain_under_public_suffix != start_domain:
            nb_ext_redir = 1
            break
    return html, len(history), nb_ext_redir, resp.url


def _get_rdap_bootstrap() -> dict:
    """IANA's free, public TLD -> RDAP-server map (data.iana.org/rdap/dns.json),
    fetched once per process and cached. Keyed by a single TLD label (e.g. "uk", not
    "co.uk" -- confirmed against the live file: all ~1,200 keys are single-label;
    a sub-delegated namespace like co.uk is handled by the "uk" registry's own server)."""
    global _rdap_bootstrap_cache
    if _rdap_bootstrap_cache is None:
        _rdap_bootstrap_cache = {}
        try:
            data = requests.get(RDAP_BOOTSTRAP_URL, timeout=REQUEST_TIMEOUT).json()
            for tlds, urls in data.get("services", []):
                for tld in tlds:
                    _rdap_bootstrap_cache[tld.lower()] = urls[0].rstrip("/")
        except (requests.RequestException, ValueError):
            pass  # leave the cache empty; _rdap_lookup's caller falls back to WHOIS
    return _rdap_bootstrap_cache


def _parse_rdap_date(s: str):
    return datetime.fromisoformat(s.replace("Z", "+00:00")).replace(tzinfo=None)


def _rdap_lookup(domain: str):
    """Return (domain_age_days, registration_length_days, found) via RDAP, the
    structured JSON successor to WHOIS -- None/False if this TLD has no RDAP server
    in the bootstrap file yet, or the lookup fails for any reason (caller falls back
    to _whois_lookup either way)."""
    tld = domain.rsplit(".", 1)[-1].lower()
    base_url = _get_rdap_bootstrap().get(tld)
    if not base_url:
        return None, None, False
    try:
        resp = requests.get(
            f"{base_url}/domain/{domain}",
            headers={"Accept": "application/rdap+json", "User-Agent": USER_AGENT},
            timeout=REQUEST_TIMEOUT,
        )
        if resp.status_code != 200:
            return None, None, False
        events = {e.get("eventAction"): e.get("eventDate") for e in resp.json().get("events", [])}
        if "registration" not in events:
            return None, None, False
        creation = _parse_rdap_date(events["registration"])
        now = datetime.now()
        age_days = (now - creation).days
        reg_len_days = (
            (_parse_rdap_date(events["expiration"]) - now).days if "expiration" in events else None
        )
        return age_days, reg_len_days, True
    except (requests.RequestException, ValueError, KeyError):
        return None, None, False


def _whois_lookup(domain: str):
    """Return (domain_age_days, registration_length_days, found) via WHOIS; None/False on failure.
    Fallback for TLDs RDAP doesn't cover yet -- see _rdap_lookup, which is tried first.

    registration_length is days remaining UNTIL expiration (from now), not the domain's
    total lifetime from creation to expiration -- confirmed against the dataset's own
    column (mean ~492 days, far too short to be "creation to expiration" for most
    long-registered domains; a disposable, soon-to-expire domain is the actual red flag
    this feature is meant to catch)."""
    try:
        w = whois_lib.whois(domain, timeout=REQUEST_TIMEOUT)
        creation, expiration = w.creation_date, w.expiration_date
        if isinstance(creation, list):
            creation = creation[0]
        if isinstance(expiration, list):
            expiration = expiration[0]
        if creation is None:
            return None, None, False
        if creation.tzinfo is not None:
            creation = creation.replace(tzinfo=None)
        if expiration is not None and expiration.tzinfo is not None:
            expiration = expiration.replace(tzinfo=None)
        now = datetime.now()
        age_days = (now - creation).days
        reg_len_days = (expiration - now).days if expiration else None
        return age_days, reg_len_days, True
    except Exception:
        return None, None, False


def _domain_age_lookup(domain: str):
    """Try RDAP (modern, structured, more reliable) first, fall back to WHOIS (older,
    text-based, more TLD coverage but fragile parsing) if RDAP has no server for this
    TLD or the lookup fails for any reason."""
    age_days, reg_len_days, found = _rdap_lookup(domain)
    if found:
        return age_days, reg_len_days, found
    return _whois_lookup(domain)


def extract_live_row(original_url: str) -> dict:
    """Return a dict with every raw column src.preprocess.load_raw() would have for
    this URL, computed live, ready to pass through src.preprocess.add_features()."""
    if "://" not in original_url:
        original_url = "http://" + original_url

    # ---------------- live fetch: redirects + HTML content ----------------
    # Fetch first, before any lexical parsing: the dataset's own URLs are mostly
    # already in canonical form (www., https, ...), so scoring the literal thing a
    # user typed (e.g. a bare "google.com") against features computed on *that*
    # string -- rather than the page it actually lands on -- is out of distribution
    # for no real reason. If the redirect chain only normalizes within the same
    # registered domain (apex -> www, http -> https, added trailing slash), we
    # compute lexical features from the final landing URL instead. A redirect to a
    # genuinely different domain is kept on the *original* URL -- that cross-domain
    # jump is exactly the kind of thing phishing detection needs to see, and
    # nb_external_redirection already flags that it happened.
    html, nb_redir, nb_ext_redir, final_url = _fetch(original_url)
    same_domain_redirect = (
        nb_redir > 0
        and nb_ext_redir == 0
        and tldextract.extract(final_url).top_domain_under_public_suffix
        == tldextract.extract(original_url).top_domain_under_public_suffix
    )
    url = final_url if same_domain_redirect else original_url

    parts = urlsplit(url)
    hostname = (parts.hostname or "").lower()
    ext = tldextract.extract(url)
    registered_domain = ext.top_domain_under_public_suffix or hostname
    subdomain = ext.subdomain or ""
    tld = ext.suffix or "none"
    path = parts.path or ""
    domain_only = (ext.domain or "").lower()

    row = {"url": original_url}

    # ---------------- lexical: whole URL / hostname / path ----------------
    row["length_url"] = len(url)
    row["length_hostname"] = len(hostname)
    row["ip"] = 1 if re.fullmatch(r"(\d{1,3}\.){3}\d{1,3}", hostname) else 0
    for ch, name in [
        (".", "nb_dots"),
        ("-", "nb_hyphens"),
        ("@", "nb_at"),
        ("?", "nb_qm"),
        ("&", "nb_and"),
        ("=", "nb_eq"),
        ("_", "nb_underscore"),
        ("~", "nb_tilde"),
        ("%", "nb_percent"),
        ("/", "nb_slash"),
        ("*", "nb_star"),
        (":", "nb_colon"),
        (",", "nb_comma"),
        (";", "nb_semicolumn"),
        ("$", "nb_dollar"),
    ]:
        row[name] = url.count(ch)
    row["nb_space"] = url.count(" ") + url.count("%20")
    row["nb_www"] = hostname.split(".").count("www")
    row["nb_com"] = url.lower().count("com")
    row["nb_dslash"] = max(url.count("//") - 1, 0)
    row["http_in_path"] = 1 if "http" in path.lower() else 0
    row["https_token"] = 1 if "https" in hostname else 0
    row["ratio_digits_url"] = sum(c.isdigit() for c in url) / len(url) if url else 0.0
    row["ratio_digits_host"] = (
        sum(c.isdigit() for c in hostname) / len(hostname) if hostname else 0.0
    )
    row["punycode"] = 1 if "xn--" in hostname else 0
    row["port"] = 1 if parts.port and parts.port not in (80, 443) else 0
    row["tld_in_path"] = 1 if tld != "none" and tld in path.lower() else 0
    row["tld_in_subdomain"] = 1 if tld != "none" and tld in subdomain.lower() else 0
    row["abnormal_subdomain"] = (
        1
        if subdomain
        and (any(c.isdigit() for c in subdomain) or subdomain.count("-") >= 2)
        else 0
    )
    row["nb_subdomains"] = (
        len([p for p in subdomain.split(".") if p]) if subdomain else 0
    )
    row["prefix_suffix"] = 1 if "-" in domain_only else 0
    letters = re.sub(r"[^a-z]", "", domain_only)
    vowels = sum(1 for c in letters if c in "aeiou")
    row["random_domain"] = 1 if len(letters) >= 6 and vowels / len(letters) < 0.2 else 0
    row["shortening_service"] = 1 if hostname in SHORTENERS else 0
    row["path_extension"] = 1 if re.search(r"\.(exe|zip|scr|bat)$", path.lower()) else 0
    (
        row["length_words_raw"],
        row["shortest_words_raw"],
        row["longest_words_raw"],
        row["avg_words_raw"],
    ) = _word_stats(url)
    _, row["shortest_word_host"], row["longest_word_host"], row["avg_word_host"] = (
        _word_stats(hostname)
    )
    _, row["shortest_word_path"], row["longest_word_path"], row["avg_word_path"] = (
        _word_stats(path)
    )
    row["char_repeat"] = _char_repeat(url)
    low_url = url.lower()
    row["phish_hints"] = sum(low_url.count(w) for w in PHISH_HINT_WORDS)
    row["domain_in_brand"] = 1 if any(b in domain_only for b in BRANDS) else 0
    row["brand_in_subdomain"] = 1 if any(b in subdomain.lower() for b in BRANDS) else 0
    row["brand_in_path"] = 1 if any(b in path.lower() for b in BRANDS) else 0
    row["suspecious_tld"] = 1 if tld in SUSPICIOUS_TLDS else 0
    row["statistical_report"] = (
        0  # approximation: no live PhishTank/StopBadware lookup wired up
    )

    # ---------------- HTML content (already fetched above) ----------------
    # Content is always from final_url, regardless of which URL the lexical features
    # above used -- so "internal vs. external" and "does the title mention the
    # domain" must be judged against final_url's domain, not a shortener/redirector's.
    row["nb_redirection"] = nb_redir
    row["nb_external_redirection"] = nb_ext_redir
    row["_page_fetched"] = bool(html)
    soup = BeautifulSoup(html, "html.parser")

    content_ext = tldextract.extract(final_url)
    content_hostname = (urlsplit(final_url).hostname or hostname).lower()
    content_registered_domain = content_ext.top_domain_under_public_suffix or content_hostname
    content_domain_only = (content_ext.domain or "").lower()

    ptr_domain = _ptr_verified_allowlist_domain(content_hostname)
    if ptr_domain:
        content_registered_domain = ptr_domain  # also makes WHOIS/DNS below target the real org, not a bare IP
        content_domain_only = tldextract.extract(ptr_domain).domain.lower()
        row["_ptr_verified_domain"] = ptr_domain
    row["_content_registered_domain"] = content_registered_domain

    anchors = soup.find_all("a")
    hrefs = [a.get("href", "") for a in anchors]
    nb_links = len(anchors)
    row["nb_hyperlinks"] = nb_links
    if nb_links:
        internal = sum(
            1
            for h in hrefs
            if _is_internal(h, content_hostname, content_registered_domain)
        )
        row["ratio_intHyperlinks"] = internal / nb_links  # 0-1 fraction, confirmed against the raw CSV (min=0, max=1)
        row["ratio_extHyperlinks"] = (nb_links - internal) / nb_links
        unsafe = sum(
            1
            for h in hrefs
            if not h or h.strip().lower() in ("#", "javascript:void(0)", "javascript:;")
        )
        row["safe_anchor"] = 100 * unsafe / nb_links
    else:
        row["ratio_intHyperlinks"] = row["ratio_extHyperlinks"] = row["safe_anchor"] = (
            0.0
        )

    css_links = soup.find_all("link", rel=lambda v: v and "stylesheet" in v)
    row["nb_extCSS"] = sum(
        1
        for c in css_links
        if c.get("href")
        and not _is_internal(c.get("href"), content_hostname, content_registered_domain)
    )
    row["ratio_extRedirection"] = float(
        row["nb_external_redirection"]
    )  # approximation, see module docstring
    row["ratio_extErrors"] = (
        0.0  # approximation: would require HEAD-checking every external link live
    )

    forms = soup.find_all("form")
    row["login_form"] = (
        1 if any(f.find("input", {"type": "password"}) for f in forms) else 0
    )

    favicon = soup.find("link", rel=lambda v: v and "icon" in v)
    row["external_favicon"] = (
        1
        if (
            favicon
            and favicon.get("href")
            and not _is_internal(
                favicon.get("href"), content_hostname, content_registered_domain
            )
        )
        else 0
    )

    tag_urls = [
        tag.get(attr)
        for tag in soup.find_all(["meta", "script", "link"])
        for attr in ("href", "src", "content")
        if tag.get(attr) and ("http://" in tag.get(attr) or "https://" in tag.get(attr))
    ]
    total_tagged = nb_links + len(tag_urls)
    row["links_in_tags"] = 100 * len(tag_urls) / total_tagged if total_tagged else 0.0

    media_srcs = [
        m.get("src", "") for m in soup.find_all(["img", "audio", "video", "source"])
    ]
    if media_srcs:
        internal_media = sum(
            1
            for s in media_srcs
            if _is_internal(s, content_hostname, content_registered_domain)
        )
        row["ratio_intMedia"] = 100 * internal_media / len(media_srcs)
        row["ratio_extMedia"] = (
            100 * (len(media_srcs) - internal_media) / len(media_srcs)
        )
    else:
        row["ratio_intMedia"] = row["ratio_extMedia"] = 0.0

    row["iframe"] = 1 if soup.find("iframe") else 0
    scripts_text = " ".join(s.get_text() for s in soup.find_all("script"))
    row["popup_window"] = 1 if "window.open(" in scripts_text else 0
    row["onmouseover"] = 1 if soup.find(onmouseover=True) else 0
    row["right_clic"] = 1 if "oncontextmenu" in html.lower() else 0
    title_text = soup.find("title").get_text().strip() if soup.find("title") else ""
    row["empty_title"] = 1 if not title_text else 0
    row["domain_in_title"] = (
        1 if content_domain_only and content_domain_only in title_text.lower() else 0
    )
    row["domain_with_copyright"] = (
        1
        if content_domain_only
        and re.search(
            r"(?:\xa9|copyright)[^\n]{0,80}" + re.escape(content_domain_only),
            html,
            re.IGNORECASE,
        )
        else 0
    )

    # ---------------- DNS / WHOIS ----------------
    # Checked against the domain actually hosting the content, not a shortener/redirector
    # (the realistic attack is a shortener hiding a freshly-registered phishing domain --
    # WHOIS on the shortener itself would mask exactly that).
    try:
        socket.gethostbyname(content_hostname)
        row["dns_record"] = (
            0  # resolves fine -- the common case (dataset's dns_record is rare=1)
        )
    except Exception:
        row["dns_record"] = 1

    age_days, reg_len_days, whois_found = _domain_age_lookup(content_registered_domain)
    row["whois_registered_domain"] = (
        0 if whois_found else 1
    )  # rare=1 ("lookup failed / unverifiable")
    row["domain_age"] = (
        age_days if age_days is not None else -1
    )  # sentinel -> clean_sentinels() turns this into NaN + a flag
    row["domain_registration_length"] = reg_len_days if reg_len_days is not None else -1
    row["_whois_found"] = whois_found

    # ---------------- not computable live; the no-reputation model never reads these ----------------
    row["google_index"] = 0
    row["page_rank"] = 0.0
    row["web_traffic"] = 0
    for c in ZERO_VARIANCE_COLS:
        row[c] = 0

    row["status"] = "unknown"
    return row

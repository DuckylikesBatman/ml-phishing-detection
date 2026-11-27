"""
Unit tests for the pure, network-free parts of src/live_features.py.

Every real bug found this session lived in this module (feature-scale errors,
redirect-handling mistakes, the bot-checkpoint scoring bug, a redirect-based SSRF
bypass, two malformed-URL crashes) -- it had zero test coverage before this file,
only end-to-end manual checks. These tests don't hit the network: _assert_safe_host
is tested against literal IP strings (getaddrinfo resolves those locally, no DNS
lookup), _fetch's redirect-chasing is tested with requests.get mocked out, and the
rest are pure string functions.

Run with: python3 -m unittest src.test_live_features -v
"""
import unittest
from unittest.mock import MagicMock, patch

from src.live_features import (
    InvalidURLError,
    UnsafeTargetError,
    _assert_safe_host,
    _char_repeat,
    _fetch,
    _is_internal,
    _registered_domain,
    _word_stats,
    _words,
    extract_live_row,
)


class WordStatsTests(unittest.TestCase):
    def test_splits_on_non_alphanumeric(self):
        self.assertEqual(_words("https://en.wikipedia.org/wiki/Phishing"),
                          ["https", "en", "wikipedia", "org", "wiki", "Phishing"])

    def test_empty_string_has_no_words(self):
        self.assertEqual(_words(""), [])
        self.assertEqual(_word_stats(""), (0, 0, 0, 0.0))

    def test_stats_match_hand_count(self):
        # "a" (1), "bcd" (3), "ef" (2) -> count=3, shortest=1, longest=3, avg=2.0
        count, shortest, longest, avg = _word_stats("a.bcd-ef")
        self.assertEqual((count, shortest, longest, avg), (3, 1, 3, 2.0))


class CharRepeatTests(unittest.TestCase):
    def test_no_repeats(self):
        self.assertEqual(_char_repeat("abcdef"), 1)

    def test_longest_run_wins_not_first_run(self):
        self.assertEqual(_char_repeat("aabbbccccd"), 4)  # "cccc"

    def test_empty_string(self):
        self.assertEqual(_char_repeat(""), 0)

    def test_single_character(self):
        self.assertEqual(_char_repeat("a"), 1)


class RegisteredDomainTests(unittest.TestCase):
    def test_subdomain_shares_registered_domain_with_root(self):
        self.assertEqual(_registered_domain("https://accounts.google.com/login", "google.com"),
                          "google.com")

    def test_different_domain_is_different(self):
        self.assertNotEqual(_registered_domain("https://evil-site.tk/", "google.com"),
                             "google.com")

    def test_relative_href_resolves_against_fallback_host(self):
        self.assertEqual(_registered_domain("/some/path", "example.com"), "example.com")


class IsInternalTests(unittest.TestCase):
    def test_same_registered_domain_is_internal(self):
        self.assertTrue(_is_internal("https://mail.google.com/x", "google.com", "google.com"))

    def test_different_domain_is_external(self):
        self.assertFalse(_is_internal("https://evil.tk/", "google.com", "google.com"))

    def test_hash_javascript_and_mailto_are_always_internal(self):
        for href in ("#", "javascript:void(0)", "mailto:a@b.com", "", "tel:+123"):
            self.assertTrue(_is_internal(href, "google.com", "google.com"), href)


class SsrfGuardTests(unittest.TestCase):
    """These resolve locally (literal IPs), so no real network call happens."""

    def test_public_ip_is_allowed(self):
        _assert_safe_host("8.8.8.8")  # must not raise

    def test_loopback_is_blocked(self):
        with self.assertRaises(UnsafeTargetError):
            _assert_safe_host("127.0.0.1")

    def test_link_local_cloud_metadata_ip_is_blocked(self):
        with self.assertRaises(UnsafeTargetError):
            _assert_safe_host("169.254.169.254")

    def test_private_rfc1918_ip_is_blocked(self):
        with self.assertRaises(UnsafeTargetError):
            _assert_safe_host("10.0.0.5")

    def test_unresolvable_hostname_does_not_raise(self):
        # DNS failure is handled by the caller (becomes "couldn't fetch"), not here
        _assert_safe_host("this-host-should-not-exist-12345.invalid")


class FetchRedirectSsrfTests(unittest.TestCase):
    """_fetch must check _assert_safe_host BEFORE each redirect hop, not after --
    otherwise a public URL that redirects to an internal address would already
    have been requested by the time anything notices."""

    def test_redirect_to_private_address_is_never_requested(self):
        redirect_resp = MagicMock()
        redirect_resp.is_redirect = True
        redirect_resp.headers = {"Location": "http://169.254.169.254/latest/meta-data/"}
        redirect_resp.status_code = 302
        redirect_resp.url = "http://public-but-redirects.example/"

        requested = []

        def fake_get(url, **kwargs):
            requested.append(url)
            if url == "http://public-but-redirects.example/":
                return redirect_resp
            raise AssertionError(f"must never request {url}")

        with patch("src.live_features.requests.get", side_effect=fake_get):
            html, nb_redir, nb_ext, final_url = _fetch("http://public-but-redirects.example/")

        self.assertEqual(requested, ["http://public-but-redirects.example/"])
        self.assertEqual((html, nb_redir, nb_ext), ("", 0, 0))

    def test_redirect_to_safe_external_domain_is_followed(self):
        redirect_resp = MagicMock()
        redirect_resp.is_redirect = True
        redirect_resp.headers = {"Location": "https://other-site.org/"}
        redirect_resp.status_code = 302

        final_resp = MagicMock()
        final_resp.is_redirect = False
        final_resp.status_code = 200
        final_resp.url = "https://other-site.org/"
        final_resp.encoding = "utf-8"
        final_resp.raw.read.return_value = b"<html></html>"

        def fake_get(url, **kwargs):
            return redirect_resp if url == "http://start-site.com/" else final_resp

        with patch("src.live_features.requests.get", side_effect=fake_get):
            html, nb_redir, nb_ext, final_url = _fetch("http://start-site.com/")

        self.assertEqual(nb_redir, 1)
        self.assertEqual(nb_ext, 1)  # start-site.com -> other-site.org is cross-domain
        self.assertEqual(final_url, "https://other-site.org/")


class MalformedUrlTests(unittest.TestCase):
    """extract_live_row must never let a malformed URL reach the Django view as a
    raw, uncaught exception -- the page promises malformed input is "handled
    gracefully, not rejected"."""

    def test_unparseable_ipv6_literal_raises_a_clean_error(self):
        with self.assertRaises(InvalidURLError):
            extract_live_row("http://[::1")

    def test_malformed_port_does_not_crash(self):
        with patch("src.live_features._fetch", return_value=("", 0, 0, "http://example.com:abc/path")):
            row = extract_live_row("http://example.com:abc/path")
        self.assertEqual(row["port"], 1)  # unparseable port treated as suspicious, not fatal


if __name__ == "__main__":
    unittest.main()

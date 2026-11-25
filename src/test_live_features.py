"""
Unit tests for the pure, network-free parts of src/live_features.py.

Every real bug found this session lived in this module (feature-scale errors,
redirect-handling mistakes, the bot-checkpoint scoring bug) -- it had zero test
coverage before this file, only end-to-end manual checks. These tests don't hit
the network: _assert_safe_host is tested against literal IP strings (getaddrinfo
resolves those locally, no DNS lookup), and the rest are pure string functions.

Run with: python3 -m unittest src.test_live_features -v
"""
import unittest

from src.live_features import (
    UnsafeTargetError,
    _assert_safe_host,
    _char_repeat,
    _is_internal,
    _registered_domain,
    _word_stats,
    _words,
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


if __name__ == "__main__":
    unittest.main()

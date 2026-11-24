from unittest.mock import patch

from django.test import TestCase

from src.preprocess import load_raw


def _sample_row(**overrides):
    """A real row from the dataset so add_features()/the pipeline sees a value for
    every raw column it expects, without hitting the network, WHOIS, or DNS."""
    row = load_raw().iloc[0].to_dict()
    row["url"] = "https://example.com"
    row["_page_fetched"] = True
    row["_whois_found"] = True
    row["_content_registered_domain"] = "example.com"
    row.update(overrides)
    return row


class IndexViewTests(TestCase):
    def test_get_shows_the_form(self):
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, "Check")

    def test_empty_url_is_rejected(self):
        resp = self.client.post("/", {"url": ""})
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, "This field is required")

    @patch("detector.views.extract_live_row")
    def test_valid_url_renders_a_verdict(self, mock_extract):
        mock_extract.return_value = _sample_row()
        resp = self.client.post("/", {"url": "https://example.com"})
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, "probability of phishing")
        self.assertContains(resp, "Top contributing feature")
        self.assertNotContains(resp, "bypasses the ML score")

    @patch("detector.views.extract_live_row")
    def test_failed_fetch_shows_a_caveat(self, mock_extract):
        mock_extract.return_value = _sample_row(_page_fetched=False, _whois_found=False)
        resp = self.client.post("/", {"url": "https://example.com"})
        self.assertContains(resp, "fetch the page itself")
        self.assertContains(resp, "No registration record found")

    @patch("detector.views.extract_live_row")
    def test_allowlisted_domain_shows_the_rule_based_badge(self, mock_extract):
        mock_extract.return_value = _sample_row(_content_registered_domain="google.com")
        resp = self.client.post("/", {"url": "https://www.google.com"})
        self.assertContains(resp, "bypasses the ML score")
        self.assertContains(resp, "google.com")
        # The underlying ML score must still be shown, never hidden.
        self.assertContains(resp, "probability of phishing")

    @patch("detector.views.extract_live_row")
    def test_non_allowlisted_domain_is_unaffected(self, mock_extract):
        mock_extract.return_value = _sample_row(_content_registered_domain="some-random-site.com")
        resp = self.client.post("/", {"url": "https://some-random-site.com"})
        self.assertNotContains(resp, "bypasses the ML score")

    @patch("detector.views.extract_live_row")
    def test_ptr_verified_ip_shows_the_reverse_dns_explanation(self, mock_extract):
        mock_extract.return_value = _sample_row(
            _content_registered_domain="github.com", _ptr_verified_domain="github.com"
        )
        resp = self.client.post("/", {"url": "140.82.112.3"})
        self.assertContains(resp, "reverse-DNS-resolves")
        self.assertContains(resp, "generic hosting-provider PTR record would NOT pass")

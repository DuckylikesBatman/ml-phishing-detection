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
    row.update(overrides)
    return row


class IndexViewTests(TestCase):
    def test_get_shows_the_form(self):
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, "Check")

    def test_get_shows_allowed_and_blocked_rules(self):
        resp = self.client.get("/")
        self.assertContains(resp, "Allowed")
        self.assertContains(resp, "Blocked automatically")
        self.assertContains(resp, "SSRF protection")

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

    @patch("detector.views.extract_live_row")
    def test_valid_url_also_shows_a_pagerank_estimate(self, mock_extract):
        mock_extract.return_value = _sample_row()
        resp = self.client.post("/", {"url": "https://example.com"})
        self.assertContains(resp, "Estimated Google PageRank")

    @patch("detector.views.extract_live_row")
    def test_failed_fetch_shows_a_caveat(self, mock_extract):
        mock_extract.return_value = _sample_row(_page_fetched=False, _whois_found=False)
        resp = self.client.post("/", {"url": "https://example.com"})
        self.assertContains(resp, "fetch the page itself")
        self.assertContains(resp, "No registration record found")

    def test_unparseable_url_shows_a_message_not_a_500(self):
        # Real end-to-end call, no mocking -- "http://[::1" is exactly the input
        # that used to reach the view as a raw, uncaught ValueError (see
        # src.test_live_features.MalformedUrlTests).
        resp = self.client.post("/", {"url": "http://[::1"})
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, "doesn&#x27;t look like a valid URL")

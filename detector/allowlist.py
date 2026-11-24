"""
A short, explicit allowlist of globally well-known domains.

This is NOT a machine-learning fix. Section 11/12/13's work (see notebooks/04 and
README.md) found no generalizable way to make the trained model score a page like
google.com near 0%: switching models or recalibrating either didn't move it, or
only "worked" by coincidence and made other real legitimate sites in the same test
set worse (documented in the project's git history). A rule like "old domain =
trustworthy" is directly contradicted by the dataset itself -- 22.7% of domains 20+
years old in the training data are labeled phishing, because attackers commonly
abuse hijacked or abandoned old domains precisely because age looks trustworthy.

So this is a plain, explicit exception list instead: a small set of globally
top-ranked domains that bypass the ML score entirely, the same way browsers and
commercial anti-phishing tools maintain allowlists for top-global-traffic sites.
It is deliberately small and only matches a domain exactly (via tldextract's
registered_domain, so it also covers that domain's own subdomains, e.g.
accounts.google.com) -- it does NOT do substring/brand matching, so it can never
be tricked by a look-alike domain the way a naive "contains 'google'" check could.

It intentionally does not try to be exhaustive: the point is a short, defensible
list of sites that are obviously never themselves a phishing page, not a general
reputation service.
"""

ALLOWLISTED_DOMAINS = frozenset({
    "google.com", "youtube.com", "wikipedia.org", "wikimedia.org",
    "facebook.com", "instagram.com", "whatsapp.com",
    "amazon.com", "twitter.com", "x.com",
    "yahoo.com", "microsoft.com", "live.com", "office.com", "bing.com",
    "apple.com", "icloud.com",
    "netflix.com", "linkedin.com", "reddit.com", "github.com", "pinterest.com",
    "tiktok.com", "baidu.com", "yandex.com", "wordpress.com", "adobe.com",
    "zoom.us", "dropbox.com", "paypal.com", "ebay.com", "spotify.com",
    "twitch.tv", "discord.com", "telegram.org", "cloudflare.com", "mozilla.org",
})


def is_allowlisted(registered_domain: str) -> bool:
    return (registered_domain or "").lower() in ALLOWLISTED_DOMAINS

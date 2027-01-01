
import re
import numpy as np

# Suspicious keywords commonly found in phishing emails
SUSPICIOUS_KEYWORDS = [
    "verify", "urgent", "password", "account suspended",
    "click here", "login", "bank", "free",
    "winner", "prize", "confirm", "update account",
    "credit card", "limited time", "security alert"
]


def extract_features(email):
    email = str(email).lower()

    # Extract URLs
    urls = re.findall(r'https?://[^\s<>"\']+', email)

    # Count suspicious keywords
    keyword_count = sum(
        email.count(keyword)
        for keyword in SUSPICIOUS_KEYWORDS
    )

    # Count shortened URLs
    shortened_domains = [
        "bit.ly", "tinyurl.com", "t.co",
        "goo.gl", "ow.ly", "is.gd"
    ]

    shortened_url_count = sum(
        email.count(domain)
        for domain in shortened_domains
    )

    # Count URLs containing IP addresses
    ip_url_pattern = r'https?://(?:\d{1,3}\.){3}\d{1,3}'
    ip_url_count = len(re.findall(ip_url_pattern, email))

    # Count email features
    features = [
        len(email),
        len(email.split()),
        len(urls),
        keyword_count,
        shortened_url_count,
        ip_url_count,
        email.count("!"),
        email.count("@"),
        email.count("$"),
        email.count("http://")
    ]

    return features


def extract_features_batch(emails):
    return np.array(
        [extract_features(email) for email in emails],
        dtype=float
    )

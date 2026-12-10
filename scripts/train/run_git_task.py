"""Validate Git repository URLs stored in evaluation provenance."""
from urllib.parse import urlsplit


def clean_repository(value):
    parsed = urlsplit(value)
    if parsed.scheme in ('http', 'https') and (parsed.username or parsed.password):
        raise ValueError('use Git credential helpers, not credentials in repository URLs')
    if '\n' in value or value.startswith('-'):
        raise ValueError('invalid Git repository')
    return value

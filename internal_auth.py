"""Small, dependency-free shared-key check for private OCR service routes."""

import hmac


def is_valid_internal_api_key(provided: str | None, expected: str | None) -> bool:
    expected_key = (expected or "").strip()
    if not expected_key or not provided:
        return False
    return hmac.compare_digest(provided, expected_key)

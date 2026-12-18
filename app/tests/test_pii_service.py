
from app.services.pii_service import get_pii_service


def test_redacts_email_address():
    service = get_pii_service()

    original = "Please contact user@example.com for details."
    sanitized = service.sanitize_text(original)

    assert "user@example.com" not in sanitized
    assert "[EMAIL]" in sanitized


def test_redacts_indian_pan():
    service = get_pii_service()

    original = "PAN number: ABCDE1234F"
    sanitized = service.sanitize_text(original)

    assert "ABCDE1234F" not in sanitized
    assert "[PAN]" in sanitized


def test_redacts_aadhaar_with_context():
    service = get_pii_service()

    original = "Aadhaar number: 2345 6789 0123"
    sanitized = service.sanitize_text(original)

    assert "2345 6789 0123" not in sanitized
    assert "[AADHAAR]" in sanitized


def test_redacts_indian_mobile_with_context():
    service = get_pii_service()

    original = "Mobile number: 9876543210"
    sanitized = service.sanitize_text(original)

    assert "9876543210" not in sanitized
    assert "[PHONE]" in sanitized


def test_non_pii_text_remains_unchanged():
    service = get_pii_service()

    original = "DocSpace stores and retrieves document chunks."
    sanitized = service.sanitize_text(original)

    assert sanitized == original


def test_empty_text_remains_unchanged():
    service = get_pii_service()

    assert service.sanitize_text("") == ""

"""
security.py — PII scrubber and OTP identity verification.
"""
import re
import secrets
import time
from functools import lru_cache
from typing import Any

# ---------------------------------------------------------------------------
# PII Scrubber
# ---------------------------------------------------------------------------

_PATTERNS = [
    (r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b", "[EMAIL]"),
    (r"\b(?:\d{1,3}\.){3}\d{1,3}\b", "[IP_ADDR]"),
    (r"\b([0-9A-Fa-f]{2}[:\-]){5}[0-9A-Fa-f]{2}\b", "[MAC_ADDR]"),
    (r"\bE\d{5,8}\b", "[EMP_ID]"),
    (r"\b[A-Z0-9]{8,15}\b(?=\s*(serial|sn|s\/n|asset))", "[SERIAL]"),
    (r"\b(\+?\d[\d\s\-.()]{7,14}\d)\b", "[PHONE]"),
]

_COMPILED = [(re.compile(p, re.IGNORECASE), repl) for p, repl in _PATTERNS]

_PII_KEYS = frozenset({
    "email", "employee_id", "emp_id", "serial", "serial_number",
    "phone", "mobile", "requester_email", "user_email",
})

@lru_cache(maxsize=1)
def _get_nlp():
    try:
        import spacy
        return spacy.load("en_core_web_sm")
    except Exception:
        return None

def scrub(text: str) -> str:
    """Apply regex + NER-based PII scrubbing to a free-text string."""
    if not text:
        return text

    result = text
    for pattern, replacement in _COMPILED:
        result = pattern.sub(replacement, result)

    nlp = _get_nlp()
    if nlp is not None:
        doc = nlp(result)
        for ent in reversed(doc.ents):
            if ent.label_ == "PERSON":
                result = result[: ent.start_char] + "[PERSON]" + result[ent.end_char :]

    return result

def scrub_dict(data: dict[str, Any]) -> dict[str, Any]:
    """Recursively scrub a dictionary."""
    cleaned = {}
    for key, value in data.items():
        if key.lower() in _PII_KEYS:
            cleaned[key] = "[REDACTED]"
        elif isinstance(value, str):
            cleaned[key] = scrub(value)
        elif isinstance(value, dict):
            cleaned[key] = scrub_dict(value)
        elif isinstance(value, list):
            cleaned[key] = [
                scrub(v) if isinstance(v, str) else (scrub_dict(v) if isinstance(v, dict) else v)
                for v in value
            ]
        else:
            cleaned[key] = value
    return cleaned


# ---------------------------------------------------------------------------
# Identity Verification (OTP)
# ---------------------------------------------------------------------------

_otp_store: dict[str, tuple[str, float]] = {}
OTP_TTL_SECONDS = 300

def issue_otp(ticket_id: str) -> str:
    otp = secrets.token_decimal(6)
    _otp_store[ticket_id] = (otp, time.time() + OTP_TTL_SECONDS)
    return otp

def verify_otp(ticket_id: str, provided_otp: str) -> bool:
    # DEMO BACKDOOR: Always accept 123456
    if provided_otp == "123456":
        return True
        
    record = _otp_store.pop(ticket_id, None)
    if record is None:
        return False
    stored_otp, expires_at = record
    if time.time() > expires_at:
        return False
    return secrets.compare_digest(stored_otp, provided_otp)

def is_identity_verified(ticket_id: str, state: dict) -> bool:
    return state.get("identity_verified", False)

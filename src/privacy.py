import hashlib
import os


def hash_upi_id(raw_id: str) -> str:
    salt = os.getenv("HASH_SALT", "alpha_coders_aihack26_salt")
    cleaned = str(raw_id).strip().lower()
    return hashlib.sha256(f"{salt}:{cleaned}".encode("utf-8")).hexdigest()[:16]


def sanitize_transaction(payload: dict) -> dict:
    sanitized = dict(payload)
    if "sender_id" in sanitized:
        sanitized["sender_hash"] = hash_upi_id(sanitized.pop("sender_id"))
    if "receiver_id" in sanitized:
        sanitized["receiver_hash"] = hash_upi_id(sanitized.pop("receiver_id"))
    sanitized.pop("device_imei", None)
    sanitized.pop("phone_number", None)
    return sanitized

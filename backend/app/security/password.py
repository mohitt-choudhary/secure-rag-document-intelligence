import base64
import hashlib

import bcrypt


def _prepare_password_bytes(password: str) -> bytes:
    """Pre-hash with SHA-256 + base64 so bcrypt never silently truncates >72-byte passwords."""
    digest = hashlib.sha256(password.encode("utf-8")).digest()
    return base64.b64encode(digest)


def hash_password(plain_password: str) -> str:
    """Hash a plaintext password using bcrypt with a fresh salt."""
    prepared = _prepare_password_bytes(plain_password)
    hashed = bcrypt.hashpw(prepared, bcrypt.gensalt(rounds=12))
    return hashed.decode("utf-8")


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify a plaintext password against a stored bcrypt hash."""
    try:
        prepared = _prepare_password_bytes(plain_password)
        return bcrypt.checkpw(prepared, hashed_password.encode("utf-8"))
    except (ValueError, TypeError):
        return False

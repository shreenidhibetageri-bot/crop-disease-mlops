"""
CropAI security helpers
=======================
 1. Settings   - secrets come from environment variables or a git-ignored ".env" file
 2. Passwords  - stored as salted scrypt hashes (never as readable text)
 3. Tokens     - signed login tokens for the per-user API endpoints
 4. Google     - checks that a Google sign-in really came from Google

Only the Python standard library is used, so there is nothing new to install.
"""
import base64
import hashlib
import hmac
import json
import os
import secrets
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ═══════════════ 1. SETTINGS (.env) ═══════════════
def load_env_file(path=None):
    """Read KEY=VALUE lines from the project's .env file into os.environ.
    A variable that is already set in the real environment wins (that is how Docker/Kubernetes
    pass secrets). Lines starting with # are comments."""
    path = path or os.path.join(ROOT_DIR, ".env")
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                value = value.strip()
                if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                    value = value[1:-1]
                os.environ.setdefault(key.strip(), value)
    except FileNotFoundError:
        pass


load_env_file()


def get_setting(name, default=None):
    value = os.environ.get(name, "").strip()
    return value if value else default


# ═══════════════ 2. PASSWORD HASHING ═══════════════
# scrypt is a slow, memory-hungry hash made for passwords: even if the database leaks,
# guessing passwords from the hashes is very expensive. Each password gets its own random salt.
_N, _R, _P = 2 ** 14, 8, 1
_PREFIX = "scrypt$"


def _b64(data):
    return base64.b64encode(data).decode("ascii")


def hash_password(password):
    salt = os.urandom(16)
    digest = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=_N, r=_R, p=_P, dklen=32)
    return f"{_PREFIX}{_N}${_R}${_P}${_b64(salt)}${_b64(digest)}"


def is_hashed(stored):
    return isinstance(stored, str) and stored.startswith(_PREFIX)


def check_password(password, stored):
    """Return (password_is_correct, stored_value_should_be_upgraded).
    Accounts created before hashing existed hold the readable value; they still work once and are
    re-saved as a hash by the caller (upgrade = True)."""
    if not isinstance(stored, str) or not stored:
        return False, False
    if is_hashed(stored):
        try:
            _, n, r, p, salt, digest = stored.split("$")
            expected = base64.b64decode(digest)
            actual = hashlib.scrypt(password.encode("utf-8"), salt=base64.b64decode(salt),
                                    n=int(n), r=int(r), p=int(p), dklen=len(expected))
            return hmac.compare_digest(actual, expected), False
        except (ValueError, TypeError):
            return False, False
    return hmac.compare_digest(stored.encode("utf-8"), password.encode("utf-8")), True


# ═══════════════ 3. LOGIN TOKENS ═══════════════
TOKEN_LIFETIME_SECONDS = 7 * 24 * 3600
_secret_cache = None


def _secret_key():
    """Key used to sign tokens. Set CROPAI_SECRET_KEY (same value on every server/pod).
    If it is missing a random key is made for this run: tokens then stop working after a restart."""
    global _secret_cache
    if _secret_cache is None:
        configured = get_setting("CROPAI_SECRET_KEY")
        if configured:
            _secret_cache = configured.encode("utf-8")
        else:
            print("⚠️  CROPAI_SECRET_KEY is not set: using a temporary key (logins end when the server restarts).")
            _secret_cache = secrets.token_bytes(32)
    return _secret_cache


def _sign(payload_b64):
    return base64.urlsafe_b64encode(hmac.new(_secret_key(), payload_b64.encode("ascii"), hashlib.sha256).digest()).decode("ascii")


def make_token(email):
    payload = base64.urlsafe_b64encode(json.dumps({"e": email.lower(), "x": int(time.time()) + TOKEN_LIFETIME_SECONDS}).encode("utf-8")).decode("ascii")
    return f"{payload}.{_sign(payload)}"


def read_token(token):
    """Return the e-mail inside a valid, unexpired token, otherwise None"""
    try:
        payload, signature = token.split(".")
        if not hmac.compare_digest(signature, _sign(payload)):
            return None
        data = json.loads(base64.urlsafe_b64decode(payload.encode("ascii")))
        if data["x"] < time.time():
            return None
        return data["e"]
    except Exception:
        return None


# ═══════════════ 4. GOOGLE SIGN-IN ═══════════════
class GoogleNotConfigured(Exception):
    """GOOGLE_CLIENT_ID is not set on the server"""


class GoogleUnavailable(Exception):
    """Google's verification service could not be reached"""


def verify_google_credential(credential):
    """Ask Google whether this sign-in token is real, was issued for OUR app and has a verified e-mail.
    Returns {"email", "name", "picture"} or None if the token is not valid.
    Without this check anyone could sign in as anybody by typing their e-mail address."""
    client_id = get_setting("GOOGLE_CLIENT_ID")
    if not client_id:
        raise GoogleNotConfigured("GOOGLE_CLIENT_ID is not set")
    if not credential:
        return None
    url = "https://oauth2.googleapis.com/tokeninfo?id_token=" + urllib.parse.quote(credential, safe="")
    try:
        with urllib.request.urlopen(url, timeout=6) as response:
            info = json.load(response)
    except urllib.error.HTTPError:
        return None                        # Google says the token is invalid or expired
    except Exception as e:
        raise GoogleUnavailable(str(e))
    if info.get("aud") != client_id:
        return None                        # a token that was made for a different app
    if info.get("iss") not in ("accounts.google.com", "https://accounts.google.com"):
        return None
    if str(info.get("email_verified")).lower() != "true" or not info.get("email"):
        return None
    return {"email": info["email"].lower(), "name": info.get("name") or "", "picture": info.get("picture") or ""}

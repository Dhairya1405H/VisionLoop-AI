from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
from contextlib import suppress
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import RLock
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator

from backend.supabase_storage import (
    is_supabase_enabled,
    sb_read_sessions,
    sb_read_users,
    sb_sync_sessions,
    sb_upsert_users,
)


UserRole = Literal["admin", "reviewer"]
SCRYPT_N = 2**14
SCRYPT_R = 8
SCRYPT_P = 1
SCRYPT_DKLEN = 32
SESSION_TTL_HOURS = 24
AUTH_LOCK = RLock()


class AuthError(Exception):
    pass


class SetupAlreadyCompletedError(AuthError):
    pass


class DuplicateUsernameError(AuthError):
    pass


class InvalidCredentialsError(AuthError):
    pass


class UserNotFoundError(KeyError):
    pass


class LastAdminProtectionError(ValueError):
    pass


class UserPublic(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_id: str
    username: str
    display_name: str
    role: UserRole
    active: bool
    created_at: datetime
    created_by: str | None = None


class StoredUser(UserPublic):
    password_hash: str


class StoredSession(BaseModel):
    model_config = ConfigDict(extra="forbid")

    token_hash: str
    user_id: str
    username: str
    created_at: datetime
    expires_at: datetime


class AuthStatusResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    setup_required: bool
    authenticated: bool
    user: UserPublic | None = None


class AuthTokenResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_at: datetime
    user: UserPublic


def _validate_username(value: str) -> str:
    cleaned = value.strip().casefold()
    if not re.fullmatch(r"[a-z0-9._-]{3,64}", cleaned):
        raise ValueError(
            "Username must be 3–64 characters using letters, digits, '.', '_', or '-'."
        )
    return cleaned


def _validate_password(value: str) -> str:
    if len(value) < 8 or len(value) > 128:
        raise ValueError("Password must be between 8 and 128 characters.")
    if value.strip() != value or not value.strip():
        raise ValueError("Password must not start or end with whitespace.")
    return value


class SetupAdminRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    username: str = Field(min_length=3, max_length=64)
    display_name: str = Field(min_length=2, max_length=100)
    password: str = Field(min_length=8, max_length=128)

    @field_validator("username")
    @classmethod
    def check_username(cls, value: str) -> str:
        return _validate_username(value)

    @field_validator("display_name")
    @classmethod
    def check_display_name(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 2:
            raise ValueError("Display name must contain at least 2 characters.")
        return cleaned

    @field_validator("password")
    @classmethod
    def check_password(cls, value: str) -> str:
        return _validate_password(value)


class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=128)

    @field_validator("username")
    @classmethod
    def normalize_username(cls, value: str) -> str:
        return value.strip().casefold()


class CreateUserRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    username: str = Field(min_length=3, max_length=64)
    display_name: str = Field(min_length=2, max_length=100)
    role: UserRole
    password: str = Field(min_length=8, max_length=128)

    @field_validator("username")
    @classmethod
    def check_username(cls, value: str) -> str:
        return _validate_username(value)

    @field_validator("display_name")
    @classmethod
    def check_display_name(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 2:
            raise ValueError("Display name must contain at least 2 characters.")
        return cleaned

    @field_validator("password")
    @classmethod
    def check_password(cls, value: str) -> str:
        return _validate_password(value)


class UpdateUserRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: UserRole | None = None
    active: bool | None = None
    password: str | None = Field(default=None, min_length=8, max_length=128)

    @field_validator("password")
    @classmethod
    def check_password(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_password(value)


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=SCRYPT_N,
        r=SCRYPT_R,
        p=SCRYPT_P,
        dklen=SCRYPT_DKLEN,
    )
    return f"scrypt${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        scheme, n_str, r_str, p_str, salt_hex, hash_hex = stored_hash.split("$")
        if scheme != "scrypt":
            return False
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(hash_hex)
        actual = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=int(n_str),
            r=int(r_str),
            p=int(p_str),
            dklen=len(expected),
        )
        return hmac.compare_digest(actual, expected)
    except (ValueError, TypeError):
        return False


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _atomic_write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = (json.dumps(payload, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    temp_path = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temp_path.open("xb") as f:
            f.write(serialized)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            with suppress(OSError):
                temp_path.unlink()


def read_users(users_path: Path) -> list[StoredUser]:
    if is_supabase_enabled():
        return [StoredUser.model_validate(item) for item in sb_read_users()]
    if not users_path.exists():
        return []
    raw = json.loads(users_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("User storage must be a JSON array.")
    return [StoredUser.model_validate(item) for item in raw]


def write_users(users_path: Path, users: list[StoredUser]) -> None:
    payload = [user.model_dump(mode="json") for user in users]
    if is_supabase_enabled():
        sb_upsert_users(payload)
        return
    _atomic_write_json(users_path, payload)


def read_sessions(sessions_path: Path) -> list[StoredSession]:
    now = datetime.now(timezone.utc)
    if is_supabase_enabled():
        sessions = [StoredSession.model_validate(item) for item in sb_read_sessions()]
        return [s for s in sessions if s.expires_at > now]
    if not sessions_path.exists():
        return []
    raw = json.loads(sessions_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("Session storage must be a JSON array.")
    sessions = [StoredSession.model_validate(item) for item in raw]
    return [s for s in sessions if s.expires_at > now]


def write_sessions(sessions_path: Path, sessions: list[StoredSession]) -> None:
    payload = [session.model_dump(mode="json") for session in sessions]
    if is_supabase_enabled():
        sb_sync_sessions(payload)
        return
    _atomic_write_json(sessions_path, payload)


def _to_public(user: StoredUser) -> UserPublic:
    return UserPublic(
        user_id=user.user_id,
        username=user.username,
        display_name=user.display_name,
        role=user.role,
        active=user.active,
        created_at=user.created_at,
        created_by=user.created_by,
    )


def create_session_for_user(
    sessions_path: Path,
    user: StoredUser,
) -> AuthTokenResponse:
    token = secrets.token_urlsafe(32)
    now = datetime.now(timezone.utc)
    expires_at = now + timedelta(hours=SESSION_TTL_HOURS)
    sessions = read_sessions(sessions_path)
    sessions.append(
        StoredSession(
            token_hash=_hash_token(token),
            user_id=user.user_id,
            username=user.username,
            created_at=now,
            expires_at=expires_at,
        )
    )
    write_sessions(sessions_path, sessions)
    return AuthTokenResponse(
        access_token=token,
        expires_at=expires_at,
        user=_to_public(user),
    )


def setup_initial_admin(
    users_path: Path,
    sessions_path: Path,
    request: SetupAdminRequest,
) -> AuthTokenResponse:
    with AUTH_LOCK:
        users = read_users(users_path)
        if users:
            raise SetupAlreadyCompletedError(
                "Initial administrator setup has already been completed."
            )
        admin_user = StoredUser(
            user_id=str(uuid4()),
            username=request.username,
            display_name=request.display_name,
            role="admin",
            active=True,
            created_at=datetime.now(timezone.utc),
            created_by="initial_setup",
            password_hash=hash_password(request.password),
        )
        write_users(users_path, [admin_user])
        return create_session_for_user(sessions_path, admin_user)


def authenticate_user(
    users_path: Path,
    sessions_path: Path,
    request: LoginRequest,
) -> AuthTokenResponse:
    with AUTH_LOCK:
        users = read_users(users_path)
        user = next((u for u in users if u.username == request.username), None)
        if user is None or not verify_password(request.password, user.password_hash):
            raise InvalidCredentialsError("Invalid username or password.")
        if not user.active:
            raise InvalidCredentialsError("This user account is deactivated.")
        return create_session_for_user(sessions_path, user)


def get_user_for_token(
    users_path: Path,
    sessions_path: Path,
    token: str | None,
) -> UserPublic | None:
    if not token or not token.strip():
        return None
    token_hash = _hash_token(token.strip())
    with AUTH_LOCK:
        sessions = read_sessions(sessions_path)
        session = next(
            (s for s in sessions if hmac.compare_digest(s.token_hash, token_hash)),
            None,
        )
        if session is None:
            return None
        users = read_users(users_path)
        user = next((u for u in users if u.user_id == session.user_id), None)
        if user is None or not user.active:
            return None
        return _to_public(user)


def revoke_token(sessions_path: Path, token: str | None) -> None:
    if not token or not token.strip():
        return
    token_hash = _hash_token(token.strip())
    with AUTH_LOCK:
        sessions = read_sessions(sessions_path)
        remaining = [
            s for s in sessions if not hmac.compare_digest(s.token_hash, token_hash)
        ]
        if len(remaining) != len(sessions):
            write_sessions(sessions_path, remaining)


def list_public_users(users_path: Path) -> list[UserPublic]:
    with AUTH_LOCK:
        return [_to_public(u) for u in read_users(users_path)]


def create_user(
    users_path: Path,
    request: CreateUserRequest,
    *,
    created_by: str,
) -> UserPublic:
    with AUTH_LOCK:
        users = read_users(users_path)
        if any(u.username == request.username for u in users):
            raise DuplicateUsernameError(f"Username '{request.username}' already exists.")
        new_user = StoredUser(
            user_id=str(uuid4()),
            username=request.username,
            display_name=request.display_name,
            role=request.role,
            active=True,
            created_at=datetime.now(timezone.utc),
            created_by=created_by,
            password_hash=hash_password(request.password),
        )
        users.append(new_user)
        write_users(users_path, users)
        return _to_public(new_user)


def update_user(
    users_path: Path,
    sessions_path: Path,
    username: str,
    request: UpdateUserRequest,
) -> UserPublic:
    target = username.strip().casefold()
    with AUTH_LOCK:
        users = read_users(users_path)
        idx = next((i for i, u in enumerate(users) if u.username == target), None)
        if idx is None:
            raise UserNotFoundError(target)
        current = users[idx]
        new_role = request.role if request.role is not None else current.role
        new_active = request.active if request.active is not None else current.active

        # Protect against removing the last active admin
        if current.role == "admin" and current.active and (new_role != "admin" or not new_active):
            other_active_admins = [
                u for u in users if u.username != target and u.role == "admin" and u.active
            ]
            if not other_active_admins:
                raise LastAdminProtectionError(
                    "At least one active administrator account must remain."
                )

        updated = current.model_copy(
            update={
                "role": new_role,
                "active": new_active,
                "password_hash": (
                    hash_password(request.password)
                    if request.password is not None
                    else current.password_hash
                ),
            }
        )
        users[idx] = updated
        write_users(users_path, users)

        if not new_active:
            sessions = read_sessions(sessions_path)
            write_sessions(
                sessions_path,
                [s for s in sessions if s.user_id != updated.user_id],
            )
        return _to_public(updated)

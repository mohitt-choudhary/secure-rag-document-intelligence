from sqlalchemy.orm import Session

from app.core.exceptions import AuthenticationError, ConflictError
from app.repositories.user_repository import UserRepository
from app.schemas.auth import TokenResponse, UserLoginRequest, UserRegisterRequest, UserResponse
from app.security.jwt import create_access_token
from app.security.password import hash_password, verify_password


class AuthService:
    """Handles user registration, authentication, and token issuance."""

    def __init__(self, db: Session) -> None:
        self.user_repo = UserRepository(db)

    def register(self, payload: UserRegisterRequest) -> TokenResponse:
        existing = self.user_repo.get_by_email(payload.email)
        if existing is not None:
            raise ConflictError("An account with this email already exists")

        user = self.user_repo.create(
            email=payload.email,
            full_name=payload.full_name,
            hashed_password=hash_password(payload.password),
        )
        token, expires_in = create_access_token(subject=user.id)
        return TokenResponse(
            access_token=token,
            expires_in=expires_in,
            user=UserResponse.model_validate(user),
        )

    def login(self, payload: UserLoginRequest) -> TokenResponse:
        user = self.user_repo.get_by_email(payload.email)
        if user is None or not verify_password(payload.password, user.hashed_password):
            raise AuthenticationError("Invalid email or password")

        if not user.is_active:
            raise AuthenticationError("User account is disabled")

        token, expires_in = create_access_token(subject=user.id)
        return TokenResponse(
            access_token=token,
            expires_in=expires_in,
            user=UserResponse.model_validate(user),
        )

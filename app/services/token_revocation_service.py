
import time
from math import ceil

from redis import Redis
from redis.exceptions import RedisError


# Raised when Redis cannot complete a token revocation operation.
# The authentication layer will handle this error in a later step.
class TokenRevocationStoreError(Exception):
    pass


class TokenRevocationService:
    """
    Handles JWT revocation using Redis.

    All API workers use the same Redis storage, so a token
    revoked by one worker is recognized by every other worker.
    """

    def __init__(
        self,
        redis_client: Redis,
        key_prefix: str = "docspace:revoked",
    ):
        # Reuse the Redis connection supplied by the application.
        self.redis = redis_client
        self.key_prefix = key_prefix

    def _get_key(self, token_id: str) -> str:
        """
        Generate a unique Redis key for a JWT ID (jti).
        """
        return f"{self.key_prefix}:{token_id}"

    def revoke_token(
        self,
        token_id: str,
        expires_at: int | float,
    ) -> None:
        """
        Store a revoked token in Redis until its JWT expires.
        """

        if not token_id:
            raise ValueError("Token ID cannot be empty")

        # Calculate how many seconds remain before JWT expiration.
        # ceil() ensures a positive fractional second is not rounded down.
        ttl = ceil(float(expires_at) - time.time())

        # No need to store tokens that have already expired.
        if ttl <= 0:
            return

        try:
            # Redis automatically removes this key after its TTL.
            self.redis.set(
                name=self._get_key(token_id),
                value="1",
                ex=ttl,
            )

        except RedisError as error:
            raise TokenRevocationStoreError(
                "Unable to store revoked token in Redis"
            ) from error

    def is_token_revoked(self, token_id: str) -> bool:
        """
        Check whether a JWT ID exists in the Redis revocation store.
        """

        if not token_id:
            return False

        try:
            # Redis EXISTS returns 1 when the key exists, otherwise 0.
            return self.redis.exists(self._get_key(token_id)) > 0

        except RedisError as error:
            raise TokenRevocationStoreError(
                "Unable to check token revocation in Redis"
            ) from error

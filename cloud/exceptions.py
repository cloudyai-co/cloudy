"""
cloud/exceptions.py
─────────────────────────────────────────────────────────────────────────────
All exceptions raised by the Cloud router.

Usage
─────
    from cloud.exceptions import ModelNotFoundError, SessionError

    try:
        router.messages.create(...)
    except ModelNotFoundError as e:
        print(f"Bad model config: {e}")
"""

from __future__ import annotations

from typing import Any, Optional


class CloudError(Exception):
    """Base class for all Cloud router exceptions."""


class ModelNotFoundError(CloudError):
    """
    Raised when a model ID is referenced that does not exist in the
    model catalogue, was not supplied via ``model_configs``, and could not
    be resolved through live gateway discovery.

    Example
    -------
        CloudRouter(strong_model="does-not-exist")
        # → ModelNotFoundError: Model 'does-not-exist' not found ...
    """


class SessionError(CloudError):
    """Raised for invalid session operations (e.g. updating a deleted session)."""


class RoutingError(CloudError):
    """
    Raised when the router cannot make a valid decision.

    This should never occur in normal use; it indicates a programming error
    in the router itself (e.g. a NaN cost value).
    """


class ConfigurationError(CloudError):
    """
    Raised when the CloudRouter is constructed with an invalid configuration,
    for example an unknown provider name, a missing API key, or an injected
    client that speaks neither the OpenAI-compatible nor the messages protocol.
    """


class ProviderError(CloudError):
    """
    Raised when an upstream model provider / gateway returns an error or
    cannot be reached.

    Attributes
    ----------
    status_code:
        HTTP status code returned by the gateway, when available.
    body:
        Raw (decoded) error body returned by the gateway, when available.
    provider:
        Name of the provider preset that served the request, when known.
    """

    def __init__(
        self,
        message: str,
        *,
        status_code: Optional[int] = None,
        body: Any = None,
        provider: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.body = body
        self.provider = provider

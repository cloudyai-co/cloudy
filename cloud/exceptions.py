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


class CloudError(Exception):
    """Base class for all Cloud router exceptions."""


class ModelNotFoundError(CloudError):
    """
    Raised when a model ID is referenced that does not exist in the
    model catalogue and was not supplied via ``model_configs``.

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
    such as a ``cheap_model`` whose price exceeds the ``strong_model``.
    """

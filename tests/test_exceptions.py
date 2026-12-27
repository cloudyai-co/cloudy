"""
tests/test_exceptions.py
Tests that the correct typed exceptions are raised in the right situations.
"""

from unittest.mock import MagicMock

import pytest

from cloud import CloudRouter
from cloud.exceptions import (
    CloudError,
    ConfigurationError,
    ModelNotFoundError,
    RoutingError,
    SessionError,
)


class TestExceptionHierarchy:
    def test_all_exceptions_inherit_from_cloud_error(self):
        from cloud.exceptions import ProviderError
        for cls in (ModelNotFoundError, SessionError, RoutingError, ConfigurationError, ProviderError):
            assert issubclass(cls, CloudError), f"{cls.__name__} must inherit CloudError"

    def test_cloud_error_inherits_exception(self):
        assert issubclass(CloudError, Exception)


class TestModelNotFoundError:
    def test_raised_for_unknown_strong_model(self):
        with pytest.raises(ModelNotFoundError, match="ghost-model"):
            CloudRouter(
                strong_model="ghost-model",
                cheap_model="claude-haiku-4-5-20251001",
                client=MagicMock(),
            )

    def test_raised_for_unknown_cheap_model(self):
        with pytest.raises(ModelNotFoundError, match="phantom-cheap"):
            CloudRouter(
                strong_model="claude-opus-4-6",
                cheap_model="phantom-cheap",
                client=MagicMock(),
            )

    def test_not_raised_for_valid_builtin_models(self):
        router = CloudRouter(
            strong_model="claude-opus-4-6",
            cheap_model="claude-haiku-4-5-20251001",
            client=MagicMock(),
        )
        assert router.strong_model == "claude-opus-4-6"

    def test_not_raised_when_model_in_custom_configs(self):
        from cloud import ModelConfig, ModelTier
        custom = ModelConfig("my-model", ModelTier.CHEAP, 0.5, 2.0)
        router = CloudRouter(
            strong_model="claude-opus-4-6",
            cheap_model="my-model",
            model_configs={"my-model": custom},
            client=MagicMock(),
        )
        assert router.cheap_model == "my-model"


class TestProviderError:
    def test_is_cloud_error(self):
        from cloud.exceptions import ProviderError
        assert issubclass(ProviderError, CloudError)

    def test_attributes(self):
        from cloud.exceptions import ProviderError
        err = ProviderError("boom", status_code=503, body='{"error": "x"}', provider="openrouter")
        assert str(err) == "boom"
        assert err.status_code == 503
        assert err.body == '{"error": "x"}'
        assert err.provider == "openrouter"

    def test_defaults(self):
        from cloud.exceptions import ProviderError
        err = ProviderError("boom")
        assert err.status_code is None
        assert err.body is None
        assert err.provider is None

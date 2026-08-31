"""
tests/test_exceptions.py
Tests that the correct typed exceptions are raised in the right situations.
"""

import pytest
from unittest.mock import MagicMock

from cloud import CloudRouter
from cloud.exceptions import (
    CloudError,
    ModelNotFoundError,
    SessionError,
    RoutingError,
    ConfigurationError,
)


class TestExceptionHierarchy:
    def test_all_exceptions_inherit_from_cloud_error(self):
        for cls in (ModelNotFoundError, SessionError, RoutingError, ConfigurationError):
            assert issubclass(cls, CloudError), f"{cls.__name__} must inherit CloudError"

    def test_cloud_error_inherits_exception(self):
        assert issubclass(CloudError, Exception)


class TestModelNotFoundError:
    def test_raised_for_unknown_strong_model(self):
        with pytest.raises(ModelNotFoundError, match="ghost-model"):
            CloudRouter(
                strong_model="ghost-model",
                cheap_model="claude-haiku-4-5-20251001",
                anthropic_client=MagicMock(),
            )

    def test_raised_for_unknown_cheap_model(self):
        with pytest.raises(ModelNotFoundError, match="phantom-cheap"):
            CloudRouter(
                strong_model="claude-opus-4-6",
                cheap_model="phantom-cheap",
                anthropic_client=MagicMock(),
            )

    def test_not_raised_for_valid_builtin_models(self):
        router = CloudRouter(
            strong_model="claude-opus-4-6",
            cheap_model="claude-haiku-4-5-20251001",
            anthropic_client=MagicMock(),
        )
        assert router.strong_model == "claude-opus-4-6"

    def test_not_raised_when_model_in_custom_configs(self):
        from cloud import ModelConfig, ModelTier
        custom = ModelConfig("my-model", ModelTier.CHEAP, 0.5, 2.0)
        router = CloudRouter(
            strong_model="claude-opus-4-6",
            cheap_model="my-model",
            model_configs={"my-model": custom},
            anthropic_client=MagicMock(),
        )
        assert router.cheap_model == "my-model"

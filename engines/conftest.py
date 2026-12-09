"""Shared pytest fixtures for the tests in ``engines/{engine}/test/``."""

import os

import pytest


@pytest.fixture(scope="session")
def engine_base_url() -> str:
    """Return the base URL of a running engine server.

    A test never starts a server. The user starts one and sets ``ENGINE_BASE_URL``.

    Returns:
        The base URL without a trailing slash, e.g. ``http://127.0.0.1:8000``.
    """
    url = os.environ.get("ENGINE_BASE_URL")
    if not url:
        pytest.skip("ENGINE_BASE_URL is not set: no engine server to test against")
    return url.rstrip("/")

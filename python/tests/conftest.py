# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0

"""Pytest configuration for asyncio testing."""

import os

from pytest import Parser

# Tests use the installed pricing map; collection must not contact GitHub.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
# Historical regression tests explicitly exercise the compatibility backend.
# Selection tests remove/override this environment value as needed.
os.environ.setdefault("BEEAI_BACKEND", "litellm")


def pytest_addoption(parser: Parser) -> None:
    """Add pytest command line options."""
    parser.addini("asyncio_mode", "default mode for async fixtures", default="strict")

# Copyright 2025 © BeeAI a Series of LF Projects, LLC
# SPDX-License-Identifier: Apache-2.0
"""Compatibility exports for utilities now shared across inference backends."""

import logging

from beeai_framework.adapters.shared.utils import (
    _parse_header_string,
    fix_double_escaped_tool_calls,
    parse_chat_model_usage,
    parse_extra_headers,
    process_structured_output,
    to_strict_json_schema,
)

__all__ = [
    "_parse_header_string",
    "fix_double_escaped_tool_calls",
    "litellm_debug",
    "parse_chat_model_usage",
    "parse_extra_headers",
    "process_structured_output",
    "to_strict_json_schema",
]


def litellm_debug(enable: bool = True) -> None:
    import litellm

    litellm.set_verbose = enable  # type: ignore
    # pyrefly: ignore [bad-assignment]
    litellm.suppress_debug_info = not enable

    # pyrefly: ignore [bad-assignment]
    litellm.suppress_debug_info = not enable
    litellm.logging = enable

    litellm_logger = logging.getLogger("LiteLLM")
    litellm_logger.setLevel(logging.DEBUG if enable else logging.CRITICAL + 1)

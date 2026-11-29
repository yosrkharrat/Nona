"""The request models check the shape of a chat request; the walker gets the original dict."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from nona.proxy.schema import ChatCompletionRequest


def test_request_keeps_unknown_fields() -> None:
    request = ChatCompletionRequest.model_validate(
        {"model": "m", "messages": [{"role": "user", "content": "hi", "x_msg": 1}], "x_unknown": {"k": 1}}
    )
    assert request.model_extra == {"x_unknown": {"k": 1}}


def test_request_rejects_empty_messages() -> None:
    with pytest.raises(ValidationError):
        ChatCompletionRequest.model_validate({"model": "m", "messages": []})


def test_request_accepts_developer_role_and_null_content() -> None:
    request = ChatCompletionRequest.model_validate(
        {
            "model": "m",
            "messages": [
                {"role": "developer", "content": "be brief"},
                {"role": "assistant", "content": None},
            ],
        }
    )
    assert [m.role for m in request.messages] == ["developer", "assistant"]


def test_request_accepts_content_parts() -> None:
    request = ChatCompletionRequest.model_validate(
        {"model": "m", "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]}
    )
    content = request.messages[0].content
    assert isinstance(content, list)
    assert content[0].text == "hi"


def test_request_rejects_unknown_role() -> None:
    with pytest.raises(ValidationError):
        ChatCompletionRequest.model_validate({"model": "m", "messages": [{"role": "boss", "content": "hi"}]})

"""The payload walker: which strings of an OpenAI chat body are user data (02 §1), in what order, and how
replacements are written back."""

from __future__ import annotations

import copy
import json

import pytest

from nona.core.walker import (
    JSON,
    MalformedPayloadError,
    UnsupportedContentError,
    replace_request_texts,
    request_texts,
    restore_response,
)


def _body() -> dict[str, JSON]:
    return {
        "model": "gpt-4o-mini",
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": [{"type": "text", "text": "b"}, {"type": "text", "text": "c"}]},
            {
                "role": "assistant",
                "name": "n",
                "content": None,
                "tool_calls": [
                    {
                        "id": "t1",
                        "type": "function",
                        "function": {"name": "send", "arguments": '{"to": "x", "n": 1, "cc": ["y"]}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "t1", "content": "z"},
        ],
        "tools": [{"type": "function", "function": {"name": "send", "description": "Send to Sami"}}],
        "response_format": {"type": "json_object"},
        "x_unknown": {"k": 1},
        "user": "u@x.com",
    }


def test_texts_in_conversation_order() -> None:
    assert request_texts(_body()) == ["sys", "b", "c", "n", "x", "y", "z", "u@x.com"]


def test_replace_round_trip_keeps_unknown_fields() -> None:
    body = _body()
    before = copy.deepcopy(body)
    out = replace_request_texts(body, request_texts(body))
    assert out == body
    assert body == before  # the input is not mutated


def test_replace_writes_back_in_place_order() -> None:
    body = _body()
    out = replace_request_texts(body, [t.upper() for t in request_texts(body)])
    messages = out["messages"]
    assert isinstance(messages, list)
    assert messages[0] == {"role": "system", "content": "SYS"}
    assert messages[1] == {
        "role": "user",
        "content": [{"type": "text", "text": "B"}, {"type": "text", "text": "C"}],
    }
    assistant = messages[2]
    assert isinstance(assistant, dict)
    assert assistant["name"] == "N"
    calls = assistant["tool_calls"]
    assert isinstance(calls, list)
    assert isinstance(calls[0], dict)
    function = calls[0]["function"]
    assert isinstance(function, dict)
    assert function["name"] == "send"  # the tool's name is not user data
    arguments = function["arguments"]
    assert isinstance(arguments, str)
    assert json.loads(arguments) == {"to": "X", "n": 1, "cc": ["Y"]}
    assert messages[3] == {"role": "tool", "tool_call_id": "t1", "content": "Z"}
    assert out["user"] == "U@X.COM"
    assert out["tools"] == body["tools"]  # developer text, not scanned


def test_broken_arguments_are_one_text() -> None:
    body: dict[str, JSON] = {
        "model": "m",
        "messages": [
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": "t", "type": "function", "function": {"name": "f", "arguments": '{"to": "Sami'}}
                ],
            }
        ],
    }
    assert request_texts(body) == ['{"to": "Sami']
    out = replace_request_texts(body, ['{"to": "PERSON_1'])
    assert request_texts(out) == ['{"to": "PERSON_1']


def test_function_call_arguments_walked() -> None:
    body: dict[str, JSON] = {
        "model": "m",
        "messages": [
            {
                "role": "assistant",
                "content": None,
                "function_call": {"name": "f", "arguments": '{"to": "Sami"}'},
            },
            {"role": "function", "name": "f", "content": "done for Sami"},
        ],
    }
    assert request_texts(body) == ["Sami", "done for Sami"]


def _with_part(part: dict[str, JSON]) -> dict[str, JSON]:
    return {"model": "m", "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}, part]}]}


def test_image_rejected_by_default() -> None:
    url = "https://img.test/sami-trabelsi.png"
    with pytest.raises(UnsupportedContentError) as caught:
        request_texts(_with_part({"type": "image_url", "image_url": {"url": url}}))
    assert caught.value.part_type == "image_url"
    assert url not in str(caught.value)


@pytest.mark.parametrize("part_type", ["input_audio", "file"])
def test_audio_and_file_rejected(part_type: str) -> None:
    with pytest.raises(UnsupportedContentError) as caught:
        request_texts(_with_part({"type": part_type, part_type: {"data": "..."}}))
    assert caught.value.part_type == part_type


def test_image_passthrough_left_untouched() -> None:
    body = _with_part({"type": "image_url", "image_url": {"url": "https://img.test/a.png"}})
    assert request_texts(body, on_image="passthrough") == ["hi"]
    out = replace_request_texts(body, ["HI"], on_image="passthrough")
    messages = out["messages"]
    assert isinstance(messages, list)
    assert isinstance(messages[0], dict)
    assert messages[0]["content"] == [
        {"type": "text", "text": "HI"},
        {"type": "image_url", "image_url": {"url": "https://img.test/a.png"}},
    ]


def test_wrong_text_count_raises() -> None:
    with pytest.raises(ValueError, match="texts"):
        replace_request_texts(_body(), ["only one"])


def test_restore_response_fields() -> None:
    response: dict[str, JSON] = {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": "Call PERSON_1",
                    "tool_calls": [
                        {
                            "id": "t",
                            "type": "function",
                            "function": {"name": "f", "arguments": '{"to": "PERSON_1"}'},
                        }
                    ],
                },
            },
            {"index": 1, "finish_reason": "stop", "message": {"role": "assistant", "content": None}},
        ],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
    }
    values = {"PERSON_1": 'Sami "the boss" Trabelsi'}

    def restore(text: str) -> str:
        for placeholder, value in values.items():
            text = text.replace(placeholder, value)
        return text

    out = restore_response(response, restore)
    choices = out["choices"]
    assert isinstance(choices, list)
    assert isinstance(choices[0], dict)
    assert isinstance(choices[1], dict)
    message = choices[0]["message"]
    assert isinstance(message, dict)
    assert message["content"] == 'Call Sami "the boss" Trabelsi'
    calls = message["tool_calls"]
    assert isinstance(calls, list)
    assert isinstance(calls[0], dict)
    function = calls[0]["function"]
    assert isinstance(function, dict)
    assert isinstance(function["arguments"], str)
    assert json.loads(function["arguments"]) == {"to": 'Sami "the boss" Trabelsi'}  # still valid JSON
    assert choices[1]["message"] == {"role": "assistant", "content": None}
    assert out["usage"] == response["usage"]
    assert out["id"] == "chatcmpl-1"


def _assistant_call(arguments: str) -> dict[str, JSON]:
    return {
        "model": "m",
        "messages": [
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": "t", "type": "function", "function": {"name": "f", "arguments": arguments}}
                ],
            }
        ],
    }


def test_duplicate_keys_in_arguments_are_one_text() -> None:
    """`json.loads` keeps only the last of two equal keys, so the first value would go upstream unscanned."""
    raw = '{"to": "Sami Trabelsi", "to": "x"}'
    assert request_texts(_assistant_call(raw)) == [raw]


def test_refusal_parts_and_field_are_texts() -> None:
    body: dict[str, JSON] = {
        "model": "m",
        "messages": [
            {"role": "assistant", "content": [{"type": "refusal", "refusal": "I won't call Sami"}]},
            {"role": "assistant", "content": None, "refusal": "Not for Sami either"},
        ],
    }
    assert request_texts(body) == ["I won't call Sami", "Not for Sami either"]
    out = replace_request_texts(body, ["A", "B"])
    assert request_texts(out) == ["A", "B"]


@pytest.mark.parametrize(
    "content",
    ["Sami Trabelsi 22 123 456", [{"type": "text", "text": "Sami Trabelsi 22 123 456"}]],
)
def test_prediction_content_is_a_text(content: JSON) -> None:
    body: dict[str, JSON] = {
        "model": "m",
        "messages": [{"role": "user", "content": "fix this"}],
        "prediction": {"type": "content", "content": content},
        "user": "u",
    }
    assert request_texts(body) == ["fix this", "Sami Trabelsi 22 123 456", "u"]
    out = replace_request_texts(body, ["a", "b", "c"])
    assert request_texts(out) == ["a", "b", "c"]


@pytest.mark.parametrize(
    "messages",
    [
        ["just a string"],
        [{"role": "user", "content": ["a bare string part"]}],
        [{"role": "user", "content": [{"type": "text", "text": {"name": "Sami"}}]}],
        [{"role": "assistant", "tool_calls": ["not a call"]}],
        [{"role": "user", "content": 42}],
    ],
)
def test_unexpected_shapes_fail_closed(messages: JSON) -> None:
    with pytest.raises(MalformedPayloadError):
        request_texts({"model": "m", "messages": messages})


# --- /code-review high on PR #116 ---------------------------------------------------------------


def test_custom_tool_call_input_is_a_text() -> None:
    body: dict[str, JSON] = {
        "model": "m",
        "messages": [
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": "t", "type": "custom", "custom": {"name": "shell", "input": "mail Sami"}}
                ],
            }
        ],
    }
    assert request_texts(body) == ["mail Sami"]
    assert request_texts(replace_request_texts(body, ["mail PERSON_1"])) == ["mail PERSON_1"]


def test_unknown_tool_call_shape_fails_closed() -> None:
    body: dict[str, JSON] = {
        "model": "m",
        "messages": [
            {"role": "assistant", "tool_calls": [{"id": "t", "type": "mystery", "mystery": {"x": "Sami"}}]}
        ],
    }
    with pytest.raises(MalformedPayloadError):
        request_texts(body)


@pytest.mark.parametrize(
    "part",
    [
        {"type": "input_text", "text": "Sami Trabelsi"},
        {"text": "Sami Trabelsi"},
        {"type": "Text", "text": "Sami Trabelsi"},
    ],
)
def test_unknown_part_types_fail_closed_even_under_passthrough(part: dict[str, JSON]) -> None:
    with pytest.raises(MalformedPayloadError):
        request_texts(_with_part(part), on_image="passthrough")


@pytest.mark.parametrize("part_type", ["input_audio", "file"])
def test_audio_and_file_rejected_even_under_passthrough(part_type: str) -> None:
    with pytest.raises(UnsupportedContentError):
        request_texts(_with_part({"type": part_type, part_type: {"data": "..."}}), on_image="passthrough")


def test_identifier_fields_are_texts() -> None:
    body: dict[str, JSON] = {
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "user": "u",
        "safety_identifier": "sami@x.tn",
        "prompt_cache_key": "cache-sami",
        "metadata": {"customer": "Sami Trabelsi", "tier": "gold"},
        "web_search_options": {
            "search_context_size": "low",
            "user_location": {"type": "approximate", "approximate": {"city": "Sfax", "country": "TN"}},
        },
    }
    assert request_texts(body) == [
        "hi",
        "u",
        "sami@x.tn",
        "cache-sami",
        "Sami Trabelsi",
        "gold",
        "Sfax",
        "TN",
    ]
    out = replace_request_texts(body, [str(i) for i in range(8)])
    assert request_texts(out) == [str(i) for i in range(8)]
    options = out["web_search_options"]
    assert isinstance(options, dict)
    assert options["search_context_size"] == "low"


@pytest.mark.parametrize(
    "raw",
    ['{"phone": 22123456}', '{"Sami Trabelsi": "vip"}', '{"ids": [1, 8123456]}'],
)
def test_arguments_with_long_numbers_or_free_text_keys_are_one_text(raw: str) -> None:
    assert request_texts(_assistant_call(raw)) == [raw]


def test_short_numbers_and_identifier_keys_still_parse() -> None:
    assert request_texts(_assistant_call('{"count": 3, "to_name": "Sami"}')) == ["Sami"]


def test_broken_arguments_are_unescaped_before_scanning() -> None:
    raw = '{"to": "\\u0633\\u0627\\u0645\\u064a", "tel": "22\\u0020123\\u0020456'
    assert request_texts(_assistant_call(raw)) == ['{"to": "سامي", "tel": "22 123 456']


def test_deep_nesting_is_malformed_not_a_crash() -> None:
    deep: JSON = "x"
    for _ in range(5000):
        deep = [deep]
    with pytest.raises(MalformedPayloadError):
        request_texts({"model": "m", "messages": [{"role": "user", "content": "hi"}], "x_unknown": deep})


def test_absent_content_stays_absent() -> None:
    body: dict[str, JSON] = {"model": "m", "messages": [{"role": "assistant", "tool_calls": []}]}
    out = replace_request_texts(body, [])
    assert out == body


def test_function_role_name_is_not_a_text() -> None:
    body: dict[str, JSON] = {
        "model": "m",
        "messages": [{"role": "function", "name": "lookup", "content": "Sami"}],
    }
    assert request_texts(body) == ["Sami"]


def test_restore_response_restores_refusal() -> None:
    response: dict[str, JSON] = {
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": None, "refusal": "not PERSON_1"}}
        ]
    }
    out = restore_response(response, lambda t: t.replace("PERSON_1", "Sami"))
    choices = out["choices"]
    assert isinstance(choices, list)
    assert isinstance(choices[0], dict)
    assert choices[0]["message"] == {"role": "assistant", "content": None, "refusal": "not Sami"}

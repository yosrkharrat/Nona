"""The chunk rewriter: one request's chat completion stream restored event by event, as the non-streaming path
restores the whole answer (spec §5.3)."""

from __future__ import annotations

import json
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from nona.core.pipeline import Nona
from nona.core.pseudonymize import Mapping, restore_counted
from nona.core.types import EntityType
from nona.core.walker import restore_response
from nona.proxy.sse import Event, EventDecoder
from nona.proxy.stream import ChunkRewriter
from tests.proxy.sse_answers import assemble, chunks, cut, sse, tool_completion
from tests.proxy.test_chat import completion

MAPPING = Nona().anonymize("Ahmed Ben Salem, +216 22 123 456, ahmed.bs@gmail.com").mapping
ANSWER: dict[str, Any] = completion("Je contacte PERSON_1 au PHONE_1, PERSON_9.")
CALL = {
    "id": "call_1",
    "type": "function",
    "function": {"name": "send", "arguments": '{"to": "PERSON_1\\u0627", "mail": "EMAIL_1"}'},
}
HEAD = {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1, "model": "gpt-4o-mini"}


def restore(text: str) -> str:
    return restore_counted(text, MAPPING).text


def restored(answer: dict[str, Any]) -> dict[str, Any]:
    return restore_response(answer, restore)


def call_arguments(answer: dict[str, Any]) -> str:
    return answer["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]


def run(body: bytes, mapping: Mapping = MAPPING) -> tuple[bytes, ChunkRewriter]:
    rewriter, decoder, out = ChunkRewriter(mapping), EventDecoder(), b""
    for event in decoder.feed(body) + decoder.end():
        out += rewriter.event(event).data
    return out + rewriter.end().data, rewriter


def events(body: bytes) -> list[str]:
    """The data of each event of `body`."""
    decoder = EventDecoder()
    return [event.data or "" for event in decoder.feed(body) + decoder.end()]


def chunk(delta: dict[str, Any], finish_reason: str | None = None, **choice: Any) -> dict[str, Any]:
    return HEAD | {"choices": [{"index": 0, "delta": delta, **choice, "finish_reason": finish_reason}]}


def data(text: str) -> Event:
    return Event((f"data: {text}",))


@given(st.lists(st.integers(1, 60), unique=True))
def test_any_cut_assembles_like_the_non_streaming_answer(cuts: list[int]) -> None:
    out, rewriter = run(sse(chunks(ANSWER, cuts)))
    assert assemble(out)["choices"] == restored(ANSWER)["choices"]
    assert rewriter.unknown == {EntityType.PERSON: 1}


@pytest.mark.parametrize("arguments", ['{"to": "PERSON_1\\u0627"}', '{"to": "PERSON_1"', "PERSON_1 x"])
def test_tool_call_arguments_are_byte_identical(arguments: str) -> None:
    # escaped non-ASCII right after a placeholder, unparsable JSON, plain text; streamed in 3-char fragments
    answer = tool_completion([{**CALL, "function": {"name": "send", "arguments": arguments}}])
    out, _ = run(sse(chunks(answer, range(3, 60, 3))))
    assert call_arguments(assemble(out)) == call_arguments(restored(answer))


def test_held_arguments_are_sent_empty_until_the_call_ends() -> None:
    answer = tool_completion([CALL])
    out, _ = run(sse(chunks(answer, range(3, 60, 3))))
    sent = [json.loads(d) for d in events(out) if d != "[DONE]"]
    deltas = [c["choices"][0]["delta"] for c in sent if c["choices"]]
    finish = next(i for i, c in enumerate(sent) if c["choices"] and c["choices"][0]["finish_reason"])
    calls = [call for delta in deltas[:finish] for call in delta.get("tool_calls", [])]
    assert len(calls) > 5
    assert all(call["function"]["arguments"] == "" for call in calls)
    assert calls[0] == {
        "index": 0,
        "id": "call_1",
        "type": "function",
        "function": {"name": "send", "arguments": ""},
    }
    want = call_arguments(restored(answer))
    assert deltas[finish] == {"tool_calls": [{"index": 0, "function": {"arguments": want}}]}
    assert "ahmed.bs@gmail.com" in want


def test_custom_and_legacy_calls_are_held_whole() -> None:
    custom = {"id": "call_2", "type": "custom", "custom": {"name": "note", "input": "PERSON_1 au PHONE_1"}}
    answer = tool_completion([custom])
    out, _ = run(sse(chunks(answer, range(2, 30, 2))))
    assert assemble(out)["choices"] == restored(answer)["choices"]
    legacy = [
        chunk({"role": "assistant", "function_call": {"name": "send", "arguments": ""}}),
        chunk({"function_call": {"arguments": '{"to": "PERS'}}),
        chunk({"function_call": {"arguments": 'ON_1\\u0627"}'}}),
        chunk({}, "function_call"),
    ]
    out, _ = run(sse(legacy))
    sent = [json.loads(d)["choices"][0]["delta"] for d in events(out)[:-1]]
    assert [d["function_call"]["arguments"] for d in sent[:3]] == ["", "", ""]
    assert sent[3] == {"function_call": {"arguments": '{"to": "PERSON_1\\u0627"}'}}  # left as written


def test_finish_reason_flushes_into_its_own_event() -> None:
    rewriter = ChunkRewriter(MAPPING)
    finished = rewriter.event(data(json.dumps(chunk({"content": "Bonjour PERSON_1"}, "stop"))))
    assert json.loads(events(finished.data)[0])["choices"][0]["delta"] == {
        "content": "Bonjour Ahmed Ben Salem"
    }
    rewriter.event(data(json.dumps(chunk({"refusal": "Non, PERSON_1"}))))
    finished = rewriter.event(data(json.dumps(chunk({}, "stop"))))
    assert json.loads(events(finished.data)[0])["choices"][0]["delta"] == {"refusal": "Ahmed Ben Salem"}
    assert finished.text_out
    assert rewriter.end().data == b""


def test_two_choices_restore_independently() -> None:
    answer: dict[str, Any] = completion("Bonjour PERSON_1 !")
    second = {
        "index": 1,
        "finish_reason": "length",
        "message": {"role": "assistant", "content": "Appelle PHONE_1."},
    }
    answer["choices"] = [*answer["choices"], second]
    streamed = chunks(answer, [11, 12])  # "Bonjour PER|S|ON_1 !" and "Appelle PHO|N|E_1."
    assert [c["choices"][0]["index"] for c in streamed[:4]] == [0, 1, 0, 1]
    out, rewriter = run(sse(streamed))
    assert assemble(out)["choices"] == restored(answer)["choices"]
    assert rewriter.unknown == {}


@pytest.mark.parametrize(
    ("fragments", "finish"),
    [(["PERSON_1", "abc"], True), (["PERS", "ON_1 ok"], True), (["Salut PERSON_1"], False)],
)
def test_strings_nested_in_the_delta_stream_per_path(fragments: list[str], finish: bool) -> None:
    # `audio.transcript` arrives in fragments the SDK concatenates; the last case is flushed by `end`
    upstream = [chunk({"role": "assistant", "content": None, "audio": {"id": "audio_1"}})]
    upstream += [chunk({"audio": {"transcript": f}}) for f in fragments]
    upstream += [chunk({}, "stop")] if finish else []
    body = sse(upstream, done=finish)
    out, _ = run(body)
    whole = assemble(out)["choices"][0]["message"]
    assert whole == restored(assemble(body))["choices"][0]["message"]
    assert whole["audio"]["transcript"] == restore("".join(fragments))


def reasoning(*entries: tuple[int, str]) -> dict[str, Any]:
    """A chunk of OpenRouter's `reasoning_details`, entries the SDK joins by `index`."""
    return chunk(
        {"reasoning_details": [{"type": "reasoning.text", "text": t, "index": i} for i, t in entries]}
    )


def assembled_like_restore_response(
    upstream: list[dict[str, Any]], mapping: Mapping, *, done: bool = True
) -> Any:
    """The rewritten stream as the SDK assembles it, checked against `restore_response` on the upstream answer
    as the SDK assembles it; its first message."""
    body = sse(upstream, done=done)
    out, _ = run(body, mapping)
    want = restore_response(assemble(body), lambda text: restore_counted(text, mapping).text)
    assert assemble(out)["choices"] == want["choices"]
    return assemble(out)["choices"][0]["message"]


@pytest.mark.parametrize(
    ("mapping", "fragments", "want"),
    [
        (Mapping({"PERSON_1": "Ahmed", "PERSON_10": "Nour"}), ["ask PERSON_1", "0 now"], "ask Nour now"),
        (Mapping({"PERSON_1": "Ahmed"}), ["ask PERSON_1", "abc now"], "ask PERSON_1abc now"),
        (MAPPING, ["PERS", "ON_1 ok"], "Ahmed Ben Salem ok"),
    ],
)
def test_indexed_list_entries_in_the_delta_stream_per_entry(
    mapping: Mapping, fragments: list[str], want: str
) -> None:
    upstream = [chunk({"role": "assistant", "content": ""}), *(reasoning((0, f)) for f in fragments)]
    message = assembled_like_restore_response([*upstream, chunk({}, "stop")], mapping)
    assert message["reasoning_details"] == [{"type": "reasoning.text", "text": want, "index": 0}]


def test_indexed_entries_hold_apart_and_flush_at_end() -> None:
    mapping = Mapping({"PERSON_1": "Ahmed", "PERSON_10": "Nour"})
    upstream = [reasoning((0, "a PERS"), (1, "b PERSON_1")), reasoning((1, "0"))]
    message = assembled_like_restore_response(upstream, mapping, done=False)
    assert [entry["text"] for entry in message["reasoning_details"]] == ["a PERS", "b Nour"]
    rewriter = ChunkRewriter(mapping)
    for event in EventDecoder().feed(sse(upstream, done=False)):
        rewriter.event(event)
    flushed = json.loads(events(rewriter.end().data)[0])
    assert flushed["choices"][0]["delta"] == {
        "reasoning_details": [{"index": 0, "text": "PERS"}, {"index": 1, "text": "Nour"}]
    }


@pytest.mark.parametrize(
    ("fragments", "want"),
    [
        (["a PERSON_1", "0 b PERSON_1"], "a Nour b Ahmed"),  # the tail held after the later fragment's text
        (["PERS", "ON_1 x PERS"], "Ahmed x PERS"),  # the placeholder starts in the earlier fragment
    ],
)
def test_a_held_tail_goes_after_the_last_same_index_fragment_of_the_finishing_chunk(
    fragments: list[str], want: str
) -> None:
    # one chunk may carry several fragments of one entry: the SDK joins them in order, then the flushed tail
    mapping = Mapping({"PERSON_1": "Ahmed", "PERSON_10": "Nour"})
    finishing = chunk(reasoning(*((0, f) for f in fragments))["choices"][0]["delta"], "stop")
    message = assembled_like_restore_response([finishing], mapping)
    assert message["reasoning_details"][0]["text"] == want


@given(st.lists(st.integers(1, 45), unique=True), st.booleans())
def test_any_cut_of_an_indexed_entry_assembles_like_the_non_streaming_answer(
    cuts: list[int], finish: bool
) -> None:
    pieces = cut(ANSWER["choices"][0]["message"]["content"], cuts)
    upstream = [reasoning((0, piece)) for piece in pieces] + ([chunk({}, "stop")] if finish else [])
    assembled_like_restore_response(upstream, MAPPING, done=finish)


def test_type_and_index_are_replaced_not_joined_at_any_depth() -> None:
    # the SDK keeps the latest `type` and `index` wherever they are: they never stream through a restorer
    upstream = [
        chunk({"x": {"type": "PERSON_", "index": "PERS"}}),
        chunk({"x": {"type": "1", "index": "ON_1"}}),
    ]
    message = assembled_like_restore_response([*upstream, chunk({}, "stop")], MAPPING)
    assert message["x"] == {"type": "1", "index": "ON_1"}


def held_call(*fragments: dict[str, Any]) -> list[dict[str, Any]]:
    return [chunk({"tool_calls": [f]}) for f in fragments] + [chunk({}, "tool_calls")]


@pytest.mark.parametrize(
    "upstream",
    [
        # a second holder next to `function`: the walker leaves the call alone, so must the stream
        held_call(
            {
                "index": 0,
                "id": "c",
                "type": "function",
                "function": {"name": "f", "arguments": ""},
                "custom": "junk",
            },
            {"index": 0, "function": {"arguments": '{"a": "PERSON_1"}'}},
        ),
        # a later `type` that isn't a string: the SDK keeps it, the walker leaves the call alone
        held_call(
            {
                "index": 0,
                "id": "c",
                "type": "function",
                "function": {"name": "f", "arguments": '{"a": "PERS'},
            },
            {"index": 0, "type": 5, "function": {"arguments": 'ON_1"}'}},
        ),
        # a `null` holder first, then the real one: restored
        held_call(
            {"index": 0, "id": "c", "type": "function", "function": None},
            {"index": 0, "function": {"name": "f", "arguments": '{"a": "PERSON_1"}'}},
        ),
    ],
)
def test_held_call_is_judged_as_the_sdk_assembles_it(upstream: list[dict[str, Any]]) -> None:
    body = sse(upstream)
    out, _ = run(body)
    assert assemble(out)["choices"] == restored(assemble(body))["choices"]


def choices(*items: dict[str, Any]) -> Event:
    return data(json.dumps(HEAD | {"choices": [{"finish_reason": None} | item for item in items]}))


def test_items_without_an_int_index_keep_their_own_state() -> None:
    # a choice indexed "z" at position 1 doesn't share a restorer with choice 1, nor a call without an index
    # at position 1 with call 1: non-streaming, neither "PERS" + "ON_1 hi" is restored
    rewriter = ChunkRewriter(MAPPING)
    rewriter.event(
        choices({"index": 0, "delta": {"content": "x"}}, {"index": "z", "delta": {"content": "PERS"}})
    )
    second = rewriter.event(choices({"index": 1, "delta": {"content": "ON_1 hi"}}))
    assert json.loads(events(second.data)[0])["choices"][0]["delta"] == {"content": "ON_1 hi"}
    flushed = json.loads(events(rewriter.end().data)[0])
    assert flushed["choices"] == [{"index": "z", "delta": {"content": "PERS"}, "finish_reason": None}]

    def calls(*items: dict[str, Any]) -> Event:
        return data(json.dumps(chunk({"tool_calls": list(items)})))

    rewriter.event(calls({"index": 0, "function": {"arguments": "a"}}))
    rewriter.event(calls({"index": 0, "function": {"arguments": "b"}}, {"function": {"arguments": "PERS"}}))
    rewriter.event(calls({"index": 1, "function": {"arguments": "ON_1 hi"}}))
    finished = rewriter.event(data(json.dumps(chunk({}, "tool_calls"))))
    assert json.loads(events(finished.data)[0])["choices"][0]["delta"]["tool_calls"] == [
        {"index": 0, "function": {"arguments": "ab"}},
        {"function": {"arguments": "PERS"}},
        {"index": 1, "function": {"arguments": "ON_1 hi"}},
    ]


def test_end_without_done_flushes_held_text() -> None:
    rewriter = ChunkRewriter(MAPPING)
    sent = rewriter.event(data(json.dumps(chunk({"content": "Bonjour PERSON_1"}))))
    assert json.loads(events(sent.data)[0])["choices"][0]["delta"] == {"content": "Bonjour "}
    end = rewriter.end()
    assert (end.text_in, end.text_out) == (False, True)
    tail = events(end.data)
    assert len(tail) == 1
    flushed = json.loads(tail[0])
    assert flushed == HEAD | {
        "choices": [{"index": 0, "delta": {"content": "Ahmed Ben Salem"}, "finish_reason": None}]
    }
    assert rewriter.end().data == b""


def test_done_comes_after_the_flush() -> None:
    rewriter = ChunkRewriter(MAPPING)
    out = b""
    for event in EventDecoder().feed(sse([chunk({"content": "Bonjour PERSON_1"})])):
        out += rewriter.event(event).data
    *_, flush, done = events(out)
    assert json.loads(flush)["choices"][0]["delta"] == {"content": "Ahmed Ben Salem"}
    assert done == "[DONE]"
    assert rewriter.end().data == b""


def test_error_event_and_non_json_restored_statelessly() -> None:
    rewriter = ChunkRewriter(MAPPING)
    error = rewriter.event(data('{"error": {"message": "bad PERSON_1", "code": null}}'))
    assert events(error.data) == ['{"error":{"message":"bad Ahmed Ben Salem","code":null}}']
    assert events(rewriter.event(data("PERSON_1")).data) == ["Ahmed Ben Salem"]
    assert events(rewriter.event(data("PERSON_9")).data) == ["PERSON_9"]
    assert rewriter.unknown == {EntityType.PERSON: 1}
    assert rewriter.end().data == b""


def test_usage_chunk_and_unknown_keys_pass_through() -> None:
    rewriter = ChunkRewriter(MAPPING)
    usage = HEAD | {"system_fingerprint": "fp_1", "choices": [], "usage": {"total_tokens": 13}}
    assert json.loads(events(rewriter.event(data(json.dumps(usage))).data)[0]) == usage
    tokens = [{"token": t, "logprob": -0.1, "bytes": [80], "top_logprobs": []} for t in ("PERS", "PERSON_1")]
    logprobs = chunk({"content": "PERSON_1"}, logprobs={"content": tokens}) | {"x_vendor": "PERSON_1"}
    sent = json.loads(events(rewriter.event(data(json.dumps(logprobs))).data)[0])
    assert [t["token"] for t in sent["choices"][0]["logprobs"]["content"]] == ["PERS", "Ahmed Ben Salem"]
    assert sent["choices"][0]["logprobs"]["content"][0]["bytes"] == [80]
    assert sent["x_vendor"] == "PERSON_1"
    assert list(sent) == list(logprobs)


def test_text_in_and_text_out() -> None:
    rewriter = ChunkRewriter(MAPPING)
    role = rewriter.event(data(json.dumps(chunk({"role": "assistant"}))))
    assert (role.text_in, role.text_out) == (False, False)
    held = rewriter.event(data(json.dumps(chunk({"content": "PERS"}))))
    assert (held.text_in, held.text_out) == (True, False)
    sent = rewriter.event(data(json.dumps(chunk({"content": "ON_1 ok"}))))
    assert (sent.text_in, sent.text_out) == (True, True)


def test_repr_shows_no_text() -> None:
    rewriter = ChunkRewriter(MAPPING)
    sent = rewriter.event(data(json.dumps(chunk({"content": "PERSON_1 ok"}))))
    assert repr(rewriter) == "<ChunkRewriter>"
    assert "Ahmed" not in repr(sent)


def test_lone_surrogate_streams_escaped() -> None:
    # llama.cpp or vLLM cutting an emoji between two chunks: `"\ud83d"` is valid JSON, not valid UTF-8
    upstream = [chunk({"role": "assistant", "content": "PERSON_1 \ud83d"}), chunk({}, "stop")]
    body = b"".join(f"data: {json.dumps(c)}\n\n".encode() for c in upstream) + b"data: [DONE]\n\n"
    out, _ = run(body)
    assert assemble(out)["choices"] == restored(assemble(body))["choices"]
    assert assemble(out)["choices"][0]["message"]["content"] == "Ahmed Ben Salem \ud83d"


def test_json_too_deep_to_parse_is_restored_as_text() -> None:
    text = '{"choices": [{"delta": {"content": "PERSON_1"}}], "x": ' + "[" * 100_000 + "]" * 100_000 + "}"
    rewriter = ChunkRewriter(MAPPING)
    sent = rewriter.event(data(text))
    assert events(sent.data) == [text.replace("PERSON_1", "Ahmed Ben Salem")]
    assert (sent.text_in, sent.text_out) == (False, False)
    assert rewriter.end().data == b""


def test_non_finite_numbers_keep_the_chunk_streamed() -> None:
    # a Python server's `-inf` logprob: the chunk is still a chunk, its text joins what the restorer held
    tokens = [{"token": "ON_1", "logprob": float("-inf"), "bytes": None, "top_logprobs": []}]
    upstream = [
        chunk({"role": "assistant", "content": "Hello PERS"}),
        chunk({"content": "ON_1 bye"}, logprobs={"content": tokens}),
        chunk({}, "stop"),
    ]
    body = sse(upstream)
    assert b"-Infinity" in body
    out, _ = run(body)
    assert assemble(out)["choices"][0]["message"]["content"] == "Hello Ahmed Ben Salem bye"
    second = next(e for e in events(out) if "-Infinity" in e)
    assert json.loads(second)["choices"][0]["logprobs"]["content"][0]["logprob"] == float("-inf")


def test_nan_in_a_chunk_still_escapes_restored_values() -> None:
    mapping = Mapping({"PERSON_1": 'O"Brien'})
    text = json.dumps(chunk({"content": "PERSON_1"}, "stop") | {"x": float("nan")})
    assert "NaN" in text
    rewriter = ChunkRewriter(mapping)
    out = rewriter.event(data(text)).data + rewriter.end().data
    sent = [json.loads(e) for e in events(out)]  # the SDK's `json.loads`, which reads NaN
    assert "".join(e["choices"][0]["delta"].get("content", "") for e in sent) == 'O"Brien'


def test_message_that_isnt_an_object_is_restored_as_text() -> None:
    final = HEAD | {
        "choices": [{"index": 0, "delta": {}, "message": "Done, PERSON_1", "finish_reason": "stop"}]
    }
    rewriter = ChunkRewriter(MAPPING)
    sent = json.loads(events(rewriter.event(data(json.dumps(final))).data)[0])
    assert sent["choices"][0]["message"] == "Done, Ahmed Ben Salem"


def test_message_in_a_chunk_restores_its_call_arguments_as_json() -> None:
    mapping = Mapping({"PERSON_1": 'O"Brien'})
    call = {"id": "call_1", "type": "function", "function": {"name": "f", "arguments": '{"name":"PERSON_1"}'}}
    message = {"role": "assistant", "content": "PERSON_1", "tool_calls": [call]}
    final: dict[str, Any] = HEAD | {
        "choices": [{"index": 0, "delta": {}, "message": message, "finish_reason": "tool_calls"}]
    }
    rewriter = ChunkRewriter(mapping)
    sent = json.loads(events(rewriter.event(data(json.dumps(final))).data)[0])
    expected: dict[str, Any] = restore_response(final, lambda t: restore_counted(t, mapping).text)
    assert sent["choices"][0]["message"] == expected["choices"][0]["message"]
    arguments = sent["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
    assert json.loads(arguments) == {"name": 'O"Brien'}
    assert sent["choices"][0]["message"]["content"] == 'O"Brien'

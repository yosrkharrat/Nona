"""Server-sent events: bytes in any split become events, events become bytes.

Line rules follow the WHATWG spec: lines end in `\\r\\n`, `\\n` or `\\r`, a blank line ends an
event, a leading U+FEFF is dropped, invalid UTF-8 is replaced. The decoder keeps each event's lines as
received, so a caller can rewrite the `data` and pass every other line through untouched.
"""

from __future__ import annotations

import codecs
import re
from dataclasses import dataclass

_LINE_END = re.compile(r"\r\n|\n|\r")


def _is_data(line: str) -> bool:
    return line == "data" or line.startswith("data:")


@dataclass(frozen=True, slots=True)
class Event:
    """One event: its lines as received, line endings and the closing blank line removed."""

    lines: tuple[str, ...]

    @property
    def data(self) -> str | None:
        """The `data` values joined with a newline; `None` when the event has no `data` line."""
        values = [line[5:].removeprefix(" ") for line in self.lines if _is_data(line)]
        return "\n".join(values) if values else None

    def with_data(self, data: str) -> Event:
        """The same non-`data` lines in order, then one `data:` line per line of `data`."""
        kept = tuple(line for line in self.lines if not _is_data(line))
        return Event(kept + tuple(f"data: {part}" for part in data.split("\n")))


def encode(event: Event) -> bytes:
    return ("\n".join(event.lines) + "\n\n").encode("utf-8")


class EventDecoder:
    """Incremental decoder: `feed` returns the events a chunk completes, `end` the one left over."""

    def __init__(self) -> None:
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._text = ""
        self._started = False
        self._lines: list[str] = []

    def feed(self, chunk: bytes) -> list[Event]:
        self._append(self._decoder.decode(chunk))
        return self._drain(final=False)

    def end(self) -> list[Event]:
        self._append(self._decoder.decode(b"", final=True))
        events = self._drain(final=True)
        if self._text:  # a last line with no line ending
            self._lines.append(self._text)
            self._text = ""
        if self._lines:
            events.append(self._take())
        return events

    def _append(self, text: str) -> None:
        if text and not self._started:
            self._started = True
            text = text.removeprefix("﻿")
        self._text += text

    def _drain(self, *, final: bool) -> list[Event]:
        events: list[Event] = []
        pos = 0
        while match := _LINE_END.search(self._text, pos):
            if match.group() == "\r" and match.end() == len(self._text) and not final:
                break  # a `\n` may follow in the next chunk
            line, pos = self._text[pos : match.start()], match.end()
            if line:
                self._lines.append(line)
            elif self._lines:
                events.append(self._take())
        self._text = self._text[pos:]
        return events

    def _take(self) -> Event:
        event = Event(tuple(self._lines))
        self._lines = []
        return event

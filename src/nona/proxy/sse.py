"""Server-sent events: bytes in any split become events, events become bytes.

Line rules follow the WHATWG spec: lines end in `\\r\\n`, `\\n` or `\\r`, a blank line ends an
event, an event the stream ends before its blank line is dropped, a leading U+FEFF is dropped, invalid UTF-8
is replaced. The decoder keeps each event's lines as received, so a caller can rewrite the `data` and pass
every other line through untouched.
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
        return Event(kept + tuple(f"data: {part}" for part in _LINE_END.split(data)))


def encode(event: Event) -> bytes:
    return ("\n".join(event.lines) + "\n\n").encode("utf-8")


class EventDecoder:
    """Incremental decoder: `feed` returns the events a chunk completes, `end` those the end completes."""

    def __init__(self) -> None:
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._pending: list[str] = []  # text after the last line end, not yet scanned
        self._started = False
        self._lines: list[str] = []

    def feed(self, chunk: bytes) -> list[Event]:
        text = self._decoder.decode(chunk)
        if not self._started and text:
            self._started = True
            text = text.removeprefix("\ufeff")
        if not text:
            return []
        held_cr = bool(self._pending) and self._pending[-1].endswith("\r")
        if not held_cr and "\n" not in text and "\r" not in text:
            self._pending.append(text)  # no line end can complete: don't rescan, don't copy
            return []
        self._pending.append(text)
        return self._drain(final=False)

    def end(self) -> list[Event]:
        """The events the end of the stream completes (a last `\\r` is a line end). An event still missing its
        blank line is dropped, as WHATWG says: a cut-off `data: {"choices…` would otherwise go on as a whole
        event, which a client's JSON parser chokes on."""
        self._pending.append(self._decoder.decode(b"", final=True))
        events = self._drain(final=True)
        self._pending, self._lines = [], []
        return events

    def _drain(self, *, final: bool) -> list[Event]:
        events: list[Event] = []
        text = "".join(self._pending)
        pos = 0
        while match := _LINE_END.search(text, pos):
            if match.group() == "\r" and match.end() == len(text) and not final:
                break  # a `\n` may follow in the next chunk
            line, pos = text[pos : match.start()], match.end()
            if line:
                self._lines.append(line)
            elif self._lines:
                events.append(self._take())
        self._pending = [text[pos:]] if pos < len(text) else []
        return events

    def _take(self) -> Event:
        event = Event(tuple(self._lines))
        self._lines = []
        return event

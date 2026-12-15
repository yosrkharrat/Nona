"""E-mail addresses: the whole address, without `mailto:` (05 §4)."""

from __future__ import annotations

import re

from nona.core.boundaries import GLUED_PLACEHOLDER
from nona.core.normalize import NormalizedDoc
from nona.core.recognizers.financial import iban_starts
from nona.core.recognizers.span import to_span
from nona.core.types import EntityType, Span

# Runs on the normalized view, which is already lower-case. The local part allows Unicode letters; the
# domain is ASCII labels and a letter-only TLD, so a sentence's final dot is not part of the address.
# A `.` before it doesn't hide it (`.a@x.com`): the address is matched from its leftmost start, so a dot
# inside a local part (`x.y@`) is never a start. The address ends before anything but a letter or a digit:
# a `-` or `_` can't end a domain, so in `a@x.com- merci` and `a@x.com_x` it was glued to the address, not
# part of it (#93).
# Failing that, before a digit: none can be in a TLD, so `a@x.com2` is the address and a digit glued to it
# (#107), which `core/pipeline.py` masks with it (#150). Unless another address follows (`a@x.com50b@y.tn`).
_DOMAIN = r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}"
_EMAIL = re.compile(
    rf"""
    (?<![\w%+-])
    [\w%+-]+(?:\.[\w%+-]+)*
    @
    (?:
        {_DOMAIN} (?![^\W_])
        | {_DOMAIN} (?=\d)(?!\d++[\w.%+-]{{0,64}}@[a-z0-9-]{{1,63}}\.[a-z0-9])
    )
    """,
    re.VERBOSE,
)


_LONGEST = max(len(t.value) for t in EntityType) + 8  # `IP_ADDRESS_123456`, and the next character


class EmailRecognizer:
    @property
    def fingerprint(self) -> str:
        """No configuration: every instance detects the same (detection cache, `core/cache.py`)."""
        return "default"

    @property
    def name(self) -> str:
        return "regex:email"

    @property
    def supported_types(self) -> frozenset[EntityType]:
        return frozenset({EntityType.EMAIL})

    def detect(self, doc: NormalizedDoc) -> list[Span]:
        spans: list[Span] = []
        for m in _EMAIL.finditer(doc.text):
            end = m.end()
            if doc.text[end : end + 1].isdigit() and iban_starts(doc.text, end - 2):
                # `a@x.comFR76 3000…`: the last two letters are the IBAN's country code.
                end -= 2
                if not _EMAIL.fullmatch(doc.text, m.start(), end):
                    continue
            end = _before_placeholder(doc, m.start(), end)
            spans.append(to_span(doc, m.start(), end, EntityType.EMAIL, 1.0, self.name))
        return spans


def _before_placeholder(doc: NormalizedDoc, start: int, end: int) -> int:
    """Where the address ends when its TLD runs into a placeholder the user typed in its issued shape:
    `a@x.comPERSON_1` is `a@x.com`, so the placeholder keeps its number (#85, #93), and so is
    `a@x.com.PERSON_1`: a `.` or `-` before the placeholder is left out. `end` when no placeholder runs into
    the domain, or when what is left wouldn't be an address: masked whole, then, never leaked."""
    at = doc.text.index("@", start, end)
    o_end = doc.origin[end - 1][1]
    # Bounded: a placeholder starting before `o_end` ends within `_LONGEST` of it, so detection stays linear.
    p = GLUED_PLACEHOLDER.search(doc.original, doc.origin[at][1], o_end + _LONGEST)
    if p is None or p.start() >= o_end:
        return end
    cut = next(i for i in range(at, end) if doc.origin[i][0] >= p.start())
    while cut > at and doc.text[cut - 1] in ".-":
        cut -= 1
    return cut if _EMAIL.fullmatch(doc.text, start, cut) else end

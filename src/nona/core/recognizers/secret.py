"""Secrets: keys and tokens a fixed prefix or shape identifies, private key blocks, JWTs (#230).

Not personal data, but what people paste next to it (a log line, a config file), and worth more to whoever
reads it. Redacted by default (`DEFAULT_POLICIES`): `[SECRET]`, in no mapping, never restored.

Read on the text **as written**, not the normalized view: case is part of a token (`AKIA…` is upper case),
and normalizing folds it. Offsets are then original offsets already, as for the NER model.

What is found:
- **Provider tokens**, by their published prefix (`_PREFIXED`). Each is taken as far as its characters go,
  from a minimum length: never a fixed length, so a longer run is masked whole and not cut after the usual
  20 or 40 characters (masks more, never less, ADR-0003). The part after the prefix must hold a digit or a
  capital letter: a hyphenated word that starts with `sk-` is no key.
- **A JWT**: three base64url parts joined by dots, the first two starting with `eyJ` (a JSON object).
- **What follows `Bearer`**, when it is 20 characters or more: the word stays.
- **A private key block** (PEM, also PGP's `PRIVATE KEY BLOCK`), from its `BEGIN` line to its `END` line
  when one follows within `MAX_BLOCK` characters. With no `END` line, only the lines after `BEGIN` that can
  be key material: base64 without a space, a `Header: value` line, a blank one; lines may be separated by a
  written `\n`, as in a JSON credentials file. So a question that quotes the `BEGIN` line keeps its text.

A token starts where no letter or digit comes before it (`task-…` holds no `sk-…`); `_`, `=`, `:`, a quote or
a bracket before it hide nothing, nor does the letter of an escape: a written `\n` or `\t`, a `%3D`, the `m`
that ends a terminal colour code.

What is not: a password in a sentence, a `password=…` assignment, a key with no prefix (an AWS secret key,
a random hex string, a UUID), a connection string's password. No rule tells those from an identifier or a
hash without masking half of every log.

Every pattern here is linear in the text: a body is one run of its characters, taken greedily, and no token
may start inside a run it could be the body of (a JWT doesn't start after `-` or `_`).
"""

from __future__ import annotations

import re

from nona.core.normalize import NormalizedDoc
from nona.core.types import EntityType, Span

NAME = "regex:secret"
_URLSAFE = "A-Za-z0-9_-"
_DOTTED = rf"(?:\.[{_URLSAFE}]+)*"  # more groups after a dot, taken with the token
# (prefix, the characters after it, how many at least, what may follow). The prefix is case-sensitive.
_PREFIXED: tuple[tuple[str, str, int, str], ...] = (
    (r"sk-", _URLSAFE, 20, ""),  # OpenAI, Anthropic (`sk-proj-`, `sk-ant-`: the rest is in the body)
    (r"gh[pousr]_", "A-Za-z0-9", 36, ""),  # GitHub
    (r"github_pat_", "A-Za-z0-9_", 22, ""),
    (r"glpat-", _URLSAFE, 20, _DOTTED),  # GitLab; newer ones end in dotted groups
    (r"A[KS]IA", "A-Z0-9", 16, ""),  # AWS access key id, long-lived or temporary
    (r"AIza", _URLSAFE, 35, ""),  # Google API key
    (r"xox[abeoprs]-", "A-Za-z0-9-", 10, ""),  # Slack
    (r"[sr]k_(?:live|test)_", "A-Za-z0-9", 16, ""),  # Stripe secret and restricted keys
    (r"whsec_", "A-Za-z0-9", 24, ""),  # Stripe webhook secret
    (r"hf_", "A-Za-z0-9", 30, ""),  # Hugging Face
    (r"npm_", "A-Za-z0-9", 36, ""),
    (r"pypi-", _URLSAFE, 50, ""),
    (r"SG\.", _URLSAFE, 16, _DOTTED),  # SendGrid: dotted parts
    (r"sbp_", "a-f0-9", 40, ""),  # Supabase personal access token
)
# The letter that ends an escape hides no token: a written `\n`, `\r` or `\t`, a `%3D`, the `m` of a colour
# code (`[32m`, `;32m`). Each holds a character no token body does (`\`, `%`, `[`, `;`), so a token still
# can't start inside a run of body characters.
_AFTER_ESCAPE = r"(?<=\\[nrt])|(?<=%[0-9A-Fa-f]{2})|(?<=[\[;][0-9]m)|(?<=[\[;][0-9]{2}m)"
# Where a token may start: after no letter or digit, or after an escape.
_LEFT = rf"(?:(?<![A-Za-z0-9])|{_AFTER_ESCAPE})"
_PROVIDER = re.compile(
    _LEFT
    + "(?:"
    + "|".join(
        rf"{prefix}(?P<b{i}>[{body}]{{{least},}}){tail}"
        for i, (prefix, body, least, tail) in enumerate(_PREFIXED)
    )
    + ")"
)
_JWT = re.compile(
    rf"(?:(?<![{_URLSAFE}])|{_AFTER_ESCAPE})eyJ[{_URLSAFE}]{{8,}}\.eyJ[{_URLSAFE}]{{8,}}\.[{_URLSAFE}]{{8,}}"
)
_BEARER = re.compile(_LEFT + r"[Bb][Ee][Aa][Rr][Ee][Rr](?:[ \t]|%20)+([A-Za-z0-9._~+/-]{20,}=*)")
_BEGIN = re.compile(r"-----BEGIN ((?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?)-----")
MAX_BLOCK = 32_768  # characters from a BEGIN line to its END line: several times the largest usual key
_LINE_END = re.compile(r"\r?\n|\\r\\n|\\n")  # a line break, or one written as an escape
# A line that can be part of a key block: base64 without a space, `Header: value`, or nothing.
_KEY_MATERIAL = re.compile(r"[ \t]*(?:[A-Za-z0-9+/=]+|[A-Za-z][A-Za-z-]*: [^\n\\]*)?[ \t]*")
_RANDOM = re.compile(r"[A-Z0-9]")  # what a generated value holds and a hyphenated word doesn't


def _key_blocks(text: str) -> list[tuple[int, int]]:
    """Each private key block, to its END line or, without one, as far as its lines can be key material."""
    blocks: list[tuple[int, int]] = []
    at = 0
    while (begin := _BEGIN.search(text, at)) is not None:
        closing = f"-----END {begin[1]}-----"
        found = text.find(closing, begin.end(), begin.end() + MAX_BLOCK)
        if found != -1:
            end = found + len(closing)
        else:
            end = pos = begin.end()
            limit = min(len(text), begin.end() + MAX_BLOCK)
            while pos <= limit:
                line_end = _LINE_END.search(text, pos, limit)
                stop = limit if line_end is None else line_end.start()
                line = text[pos:stop]
                if not _KEY_MATERIAL.fullmatch(line):
                    break
                if line.strip():
                    end = pos + len(line.rstrip())
                if line_end is None:
                    break
                pos = line_end.end()
        blocks.append((begin.start(), end))
        at = end
    return blocks


class SecretRecognizer:
    @property
    def fingerprint(self) -> str:
        """No configuration: every instance detects the same (detection cache, `core/cache.py`)."""
        return "default"

    @property
    def name(self) -> str:
        return NAME

    @property
    def supported_types(self) -> frozenset[EntityType]:
        return frozenset({EntityType.SECRET})

    def detect(self, doc: NormalizedDoc) -> list[Span]:
        text = doc.original
        found: set[tuple[int, int]] = set()
        for m in _PROVIDER.finditer(text):
            body = next(g for g in m.groups() if g is not None)
            if _RANDOM.search(body):
                found.add(m.span())
        found.update(m.span() for m in _JWT.finditer(text))
        found.update(m.span(1) for m in _BEARER.finditer(text) if _RANDOM.search(m[1]))
        found.update(_key_blocks(text))
        return [Span(start, end, EntityType.SECRET, 1.0, NAME) for start, end in sorted(found)]

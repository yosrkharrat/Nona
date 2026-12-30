"""Secrets: keys and tokens a fixed prefix or shape identifies, private key blocks, JWTs (#230).

Not personal data, but what people paste next to it (a log line, a config file), and worth more to whoever
reads it. **Off by default** (`DEFAULT_POLICIES` keeps the type): `SECRET: redact` in a policy profile turns
it on, and a secret is then `[SECRET]`, in no mapping, never restored. From Python:
`Nona(policies={**DEFAULT_POLICIES, EntityType.SECRET: Policy.REDACT})`, since `policies` replaces the
defaults: listing SECRET alone would stop redacting cards.

**A token ends where its characters do**, which can be too far: in `<key>-4242 4242 4242 4242` the key
takes `-4242`, and in `<key>.Dr Hazem Drira` the title the name needed. `Nona` therefore also reads the
message as written and keeps masked whatever that reading masks (`pipeline._and_as_written`).

**Why it is off by default** (the fourth review of #230; none of this is fixed):
- `_and_as_written` does not hold in every case. A span the policy keeps as written (an ORGANIZATION) is a
  hole like any other, so a name the as-written reading finds under it is cut away: in
  `<key>-Mme Zorgati (Clinique El Amen)` the surname goes out. And a first-pass span wins on the same
  characters whatever the policies: `<key>-42424242 42424242` gives a restorable `PHONE_1` where the
  as-written reading gives `[CARD]`.
- A `Bearer` value is trimmed of its trailing punctuation with no minimum left: `Bearer 1....` redacts
  every `1` of the conversation.
- A message that holds a secret is detected twice, so it takes up to twice as long.
- Not found: a token wrapped over several lines (a line break, a backslash or a zero-width space ends it), the
  lines of an unfinished key block that are quoted (`> `) or cut (`...`), and, past `MAX_REPEATED` different
  `Bearer` values in one message, a value repeated without the word.

**Found first, then hidden from everything else.** `Nona` calls `secret_spans` on a message before any
recognizer runs, and gives the recognizers the message with each secret turned into line breaks, same
length (`core/pipeline.py`). So no other span can hold a key, cut one in two or carry it under its own
policy: the e-mail an address pattern reads in `https://<token>@github.com`, a model's span over
`OpenAI <key>`, the digits of a phone inside a token. This is not a `Recognizer` among the others, and it
is not in `default_recognizers()`; `SecretRecognizer` is for a caller who wants the spans alone, and `Nona`
refuses a recognizer that reports SECRET while the type is off.

Read on the text **as written**: case is part of a token (`AKIA…` is upper case).

What is found:
- **Provider tokens**, by their published prefix (`_PREFIXED`). Each is taken as far as its characters go,
  from a minimum length: never a fixed length, so a longer run is masked whole and not cut after the usual
  20 or 40 characters (masks more, never less, ADR-0003). The part after the prefix must hold a digit or a
  capital letter: a hyphenated word that starts with `sk-` is no key.
- **A JWT**: three base64url parts joined by dots, the first two starting with `eyJ` (a JSON object).
- **What follows `Bearer`**, when it is 20 characters or more, percent escapes included: the word stays, and
  so does a full stop after the value. The same value elsewhere in the message is taken too.
- **A private key block** (PEM, also PGP's `PRIVATE KEY BLOCK`), from its `BEGIN` line to its `END` line
  when one follows within `MAX_BLOCK` characters and before another `BEGIN` line. Otherwise the lines after
  `BEGIN` that can be key material: `Header: value` lines first, then base64 without a space (not a lone
  word such as `Merci`), blank lines between; lines may be separated by a written `\\n`, as in a JSON
  credentials file. So a question that quotes the `BEGIN` line keeps its text.

Where a token may start. A long prefix that no word holds (`ghp_`, `github_pat_`, `glpat-`…) is read
anywhere, also glued to a letter, a digit or a typed placeholder (`PERSON_1ghp_…`). A short one that words
do hold (`sk-` in `task-`, `sk_test_` in `task_test_`, `AKIA`, a JWT's `eyJ`) needs no letter or digit
before it, except the letter that ends an escape: a written `\\n` or `\\t`, `\\u003d`, `%3D`, the `m` of a
terminal colour code.

What is not found: a password in a sentence, a `password=…` assignment, a key with no prefix (an AWS secret
key, a random hex string, a UUID), a connection string's password. No rule tells those from an identifier
or a hash without masking half of every log.

Every pattern is linear in the text: a body is one run of its characters, taken greedily, and a short-prefix
token can't start inside a run it could be the body of.
"""

from __future__ import annotations

import re

from nona.core.normalize import NormalizedDoc
from nona.core.types import EntityType, Span

NAME = "regex:secret"
_URLSAFE = "A-Za-z0-9_-"
_DOTTED = rf"(?:\.[{_URLSAFE}]+)*"  # more groups after a dot, taken with the token
# The letter that ends an escape hides no token: a written `\n`, `\r` or `\t`, `\uXXXX`, `%XX`, the `m` of a
# colour code (`[32m`, `;196m`). Each holds a character no token body does (`\`, `%`, `[`, `;`), so a token
# still can't start inside a run of body characters.
_AFTER_ESCAPE = (
    r"(?<=\\[nrt])|(?<=\\u[0-9A-Fa-f]{4})|(?<=%[0-9A-Fa-f]{2})"
    r"|(?<=[\[;][0-9]m)|(?<=[\[;][0-9]{2}m)|(?<=[\[;][0-9]{3}m)"
)
_WORD_START = rf"(?:(?<![A-Za-z0-9])|{_AFTER_ESCAPE})"
# (a literal every such token holds, its prefix, the characters after it, how many at least, what may follow,
# read anywhere). The prefix is case-sensitive. "Anywhere" is for a prefix no ordinary word holds. A pattern
# only runs on a text that holds its literal, so an ordinary message costs a few substring searches.
_PREFIXED: tuple[tuple[str, str, str, int, str, bool], ...] = (
    ("sk-", r"sk-", _URLSAFE, 20, "", False),  # OpenAI, Anthropic (`sk-proj-`, `sk-ant-`: in the body)
    ("gh", r"gh[pousr]_", "A-Za-z0-9_", 36, "", True),  # GitHub; `_` so a second token glued on is taken too
    ("github_pat_", r"github_pat_", "A-Za-z0-9_", 22, "", True),
    ("glpat-", r"glpat-", _URLSAFE, 20, _DOTTED, True),  # GitLab; newer ones end in dotted groups
    ("IA", r"A[KS]IA", "A-Z0-9", 16, "", False),  # AWS access key id, long-lived or temporary
    ("AIza", r"AIza", _URLSAFE, 35, "", False),  # Google API key
    ("xox", r"xox[abeprs]-", "A-Za-z0-9-", 10, "", False),  # Slack
    ("k_", r"[sr]k_(?:live|test)_", "A-Za-z0-9_", 16, "", False),  # Stripe (`task_test_…` is a name)
    ("whsec_", r"whsec_", "A-Za-z0-9+/=_", 24, "", True),  # Stripe webhook secret (base64)
    ("hf_", r"hf_", "A-Za-z0-9", 30, "", False),  # Hugging Face
    ("npm_", r"npm_", "A-Za-z0-9", 36, "", False),
    ("pypi-", r"pypi-", _URLSAFE, 50, "", True),
    ("SG.", r"SG\.", _URLSAFE, 16, _DOTTED, False),  # SendGrid: dotted parts
    ("sbp_", r"sbp_", "a-f0-9", 40, "", True),  # Supabase personal access token
)
_PROVIDERS = tuple(
    (literal, re.compile(rf"{'' if anywhere else _WORD_START}{prefix}([{body}]{{{least},}}){tail}"))
    for literal, prefix, body, least, tail, anywhere in _PREFIXED
)
_JWT = re.compile(
    rf"(?:(?<![{_URLSAFE}])|{_AFTER_ESCAPE})eyJ[{_URLSAFE}]{{8,}}\.eyJ[{_URLSAFE}]{{8,}}\.[{_URLSAFE}]*"
)
_BEARER = re.compile(_WORD_START + r"[Bb][Ee][Aa][Rr][Ee][Rr](?:[ \t]|%20)+([A-Za-z0-9._~+/%|-]{20,}=*)")
_BEGIN = re.compile(r"-----BEGIN ((?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?)-----")
MAX_REPEATED = 32  # Bearer values looked for again in their message
MAX_BLOCK = 32_768  # characters from a BEGIN line to its END line: past that, only key material is taken
_LINE_END = re.compile(r"\r?\n|\\r\\n|\\n")  # a line break, or one written as an escape
_BASE64 = re.compile(r"[A-Za-z0-9+/=]+")
_HEADER = re.compile(r"[A-Za-z][A-Za-z-]*: ")
_RANDOM = re.compile(r"[A-Z0-9]")  # what a generated value holds and a hyphenated word doesn't


def _base64_line(line: str) -> bool:
    """A line of key material: base64 without a space, and not just a word (`Merci`): 16 characters or
    more, or a digit or one of `+/=` in it."""
    if _BASE64.fullmatch(line) is None:
        return False
    return len(line) >= 16 or any(c.isdigit() or c in "+/=" for c in line)


def _key_blocks(text: str) -> list[tuple[int, int]]:
    """Each private key block: to its END line, or as far as its lines can be key material. Each `BEGIN`
    line is looked at up to the next one, so the work is in proportion to the text."""
    blocks: list[tuple[int, int]] = []
    begin = _BEGIN.search(text)
    while begin is not None:
        following = _BEGIN.search(text, begin.end())
        until = len(text) if following is None else following.start()
        closing = f"-----END {begin[1]}-----"
        found = text.find(closing, begin.end(), min(begin.end() + MAX_BLOCK, until))
        if found != -1:
            end = found + len(closing)
        else:  # no END line in reach: the lines that can be key material, however many
            end = pos = begin.end()
            headers = True  # `Proc-Type: …`, `Version: …`: only before the first line of base64
            while pos <= until:
                line_end = _LINE_END.search(text, pos, until)
                stop = until if line_end is None else line_end.start()
                line = text[pos:stop].strip(" \t")
                if line.startswith(closing):  # the END line, past `MAX_BLOCK`
                    end = text.index(closing, pos) + len(closing)
                    break
                if _base64_line(line):
                    headers = False
                elif line and not (headers and _HEADER.match(line) is not None and "\\" not in line):
                    break
                if line:
                    end = text.rindex(line[-1], pos, stop) + 1
                if line_end is None:
                    break
                pos = line_end.end()
        blocks.append((begin.start(), end))
        begin = following
    return blocks


def secret_spans(text: str) -> list[tuple[int, int]]:
    """Where the secrets of `text` are: sorted, and never overlapping (a later one that touches an earlier
    one is joined to it)."""
    found: list[tuple[int, int]] = []
    for literal, pattern in _PROVIDERS:
        if literal in text:
            found.extend(m.span() for m in pattern.finditer(text) if _RANDOM.search(m[1]))
    if "eyJ" in text:
        found.extend(m.span() for m in _JWT.finditer(text))
    if "earer" in text or "EARER" in text or "bearer" in text.lower():
        values: dict[str, None] = {}
        for m in _BEARER.finditer(text):
            start, end = m.span(1)
            while end > start and text[end - 1] in "./-~|":  # a full stop after it is the sentence's
                end -= 1
            if _RANDOM.search(text, start, end):
                found.append((start, end))
                values[text[start:end]] = None
        # A value named by its cue once is the same value where it comes back without it. Only the first
        # few: a log of thousands of tokens names each one by its cue.
        for value in list(values)[:MAX_REPEATED]:
            at = text.find(value)
            while at != -1:
                found.append((at, at + len(value)))
                at = text.find(value, at + len(value))
    if "-----BEGIN " in text:
        found.extend(_key_blocks(text))
    merged: list[tuple[int, int]] = []
    for start, end in sorted(found):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


class SecretRecognizer:
    """`secret_spans` as a recognizer, for a caller who wants them alone. `Nona` doesn't use it."""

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
        return [Span(a, b, EntityType.SECRET, 1.0, NAME) for a, b in secret_spans(doc.original)]

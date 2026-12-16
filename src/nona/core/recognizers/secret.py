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
- **A PEM private key block**, from its `BEGIN … PRIVATE KEY` line to its `END` line, or to the end of the
  text when there is none.

A token starts where no letter or digit comes before it (`task-…` holds no `sk-…`); `_`, `=`, `:`, a quote or
a bracket before it hide nothing.

What is not: a password in a sentence, a `password=…` assignment, a key with no prefix (an AWS secret key,
a random hex string, a UUID), a connection string. No rule tells those from an identifier or a hash without
masking half of every log.
"""

from __future__ import annotations

import re

from nona.core.normalize import NormalizedDoc
from nona.core.types import EntityType, Span

NAME = "regex:secret"
_URLSAFE = "A-Za-z0-9_-"
# (prefix, the characters after it, how many at least). The prefix is literal and case-sensitive.
_PREFIXED: tuple[tuple[str, str, int], ...] = (
    (r"sk-", _URLSAFE, 20),  # OpenAI, Anthropic (`sk-proj-`, `sk-ant-`: the rest is in the body)
    (r"gh[pousr]_", "A-Za-z0-9", 36),  # GitHub
    (r"github_pat_", "A-Za-z0-9_", 22),
    (r"glpat-", _URLSAFE, 20),  # GitLab
    (r"A[KS]IA", "A-Z0-9", 16),  # AWS access key id, long-lived or temporary
    (r"AIza", _URLSAFE, 35),  # Google API key
    (r"xox[abeoprs]-", "A-Za-z0-9-", 10),  # Slack
    (r"[sr]k_(?:live|test)_", "A-Za-z0-9", 16),  # Stripe secret and restricted keys
    (r"whsec_", "A-Za-z0-9", 24),  # Stripe webhook secret
    (r"hf_", "A-Za-z0-9", 30),  # Hugging Face
    (r"npm_", "A-Za-z0-9", 36),
    (r"pypi-", _URLSAFE, 50),
    (r"SG\.", "A-Za-z0-9_.-", 40),  # SendGrid: two dotted parts
    (r"sbp_", "a-f0-9", 40),  # Supabase personal access token
)
_LEFT = r"(?<![A-Za-z0-9])"
_PROVIDER = re.compile(
    _LEFT + "(?:" + "|".join(rf"{prefix}(?P<b{i}>[{body}]{{{least},}})" for i, (prefix, body, least) in
                             enumerate(_PREFIXED)) + ")"
)  # fmt: skip
_JWT = re.compile(_LEFT + rf"eyJ[{_URLSAFE}]{{8,}}\.eyJ[{_URLSAFE}]{{8,}}\.[{_URLSAFE}]{{8,}}")
_BEARER = re.compile(r"(?<![A-Za-z0-9])[Bb][Ee][Aa][Rr][Ee][Rr][ \t]+([A-Za-z0-9._~+/-]{20,}=*)")
_KEY_LINE = r"(?:[A-Z0-9]+ )*PRIVATE KEY-----"
_PEM = re.compile(rf"-----BEGIN {_KEY_LINE}.*?(?:-----END {_KEY_LINE}|\Z)", re.DOTALL)
_RANDOM = re.compile(r"[A-Z0-9]")  # what a generated value holds and a hyphenated word doesn't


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
        found.update(m.span() for m in _PEM.finditer(text))
        return [Span(start, end, EntityType.SECRET, 1.0, NAME) for start, end in sorted(found)]

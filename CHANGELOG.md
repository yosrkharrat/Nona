# Changelog

What changed in each release, written by hand from the Conventional Commit history. Releases follow
[docs/RELEASING.md](docs/RELEASING.md); each version has a `## [X.Y.Z] - date` heading, which the release
workflow checks before it builds anything.

## [Unreleased]

### Fixed
- A family name in lowercase right after a person's name was often sent, and the first name with it:
  `m3a Mootez ben salah` went out as `m3a Mootez PERSON_1`. After a name, `ben` and a word (`ben el kahla` too),
  or a surname from Nona's lists, is masked now; and a first name that the model is unsure of is kept when such
  a family name follows it ([#83](https://github.com/yosrkharrat/Nona/issues/83)). With the real model, on 336
  generated sentences, part of the name was sent in 104; it is 41 now. Most of those left are a surname that
  isn't listed and has no `ben` (`Sami zghal`), the others a name the model doesn't see at all. The family name
  gets a placeholder of its own (`PERSON_1 PERSON_2`), new at each mention, so that it can't merge two people of
  one family; it isn't looked for on its own in later messages. Known costs: the French filler `ben` after a
  name is masked (`Sami ben alors` is `PERSON_1 PERSON_2`), and so is a word with a capital before `ben` that
  the model took for a person (`Maison ben salah`), then also in later messages; both are restored as written.
  A first name found this way links to an earlier person of that first name, as a bare one does: after
  `Mootez Jaouadi`, `Mootez ben zghal` is restored as `Mootez Jaouadi ben zghal`. Dev counts are unchanged.

### Changed
- Dates right after `nhar` (day) and ranges of years right after `sna` (year) are let through too: `nhar
  27-12-2026`, `sna 2024-2025` ([#105](https://github.com/yosrkharrat/Nona/issues/105)).

## [0.2.1] - 2026-12-30

### Fixed
- A name was often sent in part when its accents were written as separate characters (NFD, as in macOS file
  names and text copied from some PDFs): `Bonjour, je suis Hélène Trabelsi` went out as `Bonjour, je suis Hélène
  PERSON_1`. The NER model splits words at those characters; it now reads the letters with their accents
  (and the Arabic hamza) joined, and the text is masked and restored as written. On 84 generated sentences
  with accented names, part of the name was sent in 44; it is 2 now, as with ordinary accents
  ([#242](https://github.com/yosrkharrat/Nona/issues/242)). Dev counts are unchanged.
- Two people that the NER model returns as one name with `&` or `+` between them had one placeholder: after `Hi
  Ali & Ines`, the message `Ines a répondu` was sent as `PERSON_1 a répondu` and restored as `Ali & Ines a
  répondu`. They are `PERSON_1 & PERSON_2` now, when each starts with its own first name from Nona's lists
  ([#82](https://github.com/yosrkharrat/Nona/issues/82)). The separator is sent as written; nothing else that
  was masked is. Otherwise they still share a placeholder: a first name that isn't listed, or a line break, a
  comma or a word between them (`Sami chaf Ali`). Known limits, none of which sends a masked value in clear:
  after `Mohamed Ali`, the text `Mohamed & Ali` has one placeholder twice and is restored as `Mohamed Ali &
  Mohamed Ali`; after `nour & amal`, both words are masked in later messages, also as ordinary words; after
  `Sami, & Ali`, a later `Sami` is restored as `Sami,`. Dev counts are unchanged.

### Changed
- The NER model reads the new short messages of a request together, up to 8 per call, instead of one by one
  ([#166](https://github.com/yosrkharrat/Nona/issues/166), first step). On an Apple M4, detection takes about a
  third less time for two new short messages, and about 60% less for eight. One new message, or a long one,
  takes as long as before. The spans found on `dev` are the same. In a trace, each group read together adds one
  `nona.detect` span. A caller's own `NerModel` is read one message at a time, as before, unless its class
  defines `predict_batch`.
- Dates and ranges of years right after a date word are no longer masked as phone numbers: `le 2026-12-27`,
  `du 27.12.2026 au 03.01.2027`, `année 2024-2025`, `on 2026-12-27`, `يوم 27-12-2026`
  ([#105](https://github.com/yosrkharrat/Nona/issues/105)). Only dates that exist, from 2000 to 2049, in a
  message that speaks of no phone, call or birth (`tel`, `numéro`, `appelle`, `née le`, `رقم`…). Any other date
  stays masked, as before: alone in a message, in a value of a tool call, or after a word that isn't in the
  list; and then the other dates of its message stay masked too. **This can send a number that was masked
  before**: a phone written exactly like a date, right after such a word, in a message that says nothing of a
  phone (`c'est le 20-12-2026`). Dev counts are unchanged.

## [0.2.0] - 2026-12-30

### Added
- Secrets can be redacted, **off by default**: with `SECRET: redact` in a policy profile, an API key or a
  token with a known prefix (OpenAI, Anthropic, GitHub, GitLab, AWS key ids, Google, Slack, Stripe, Hugging
  Face, npm, PyPI, SendGrid, Supabase), a JWT, what follows `Bearer`, and a private key block become
  `[SECRET]` and are never restored. They are found before anything else, so no other value can hold one:
  `https://<token>@github.com` loses the token, not an e-mail address. Left off, nothing changes: every
  message is read as before. Not found when on: a password in a sentence, a `password=…` assignment, a key
  with no prefix, a token wrapped over several lines, a private key with no `END` line whose lines are
  quoted (`> `) or cut (`...`), and, past 32 different `Bearer` values in one message, a value repeated
  without the word. Why it is off: turned on, a name or a card written right against a key can be masked
  less than without the key, a `Bearer` value made of punctuation redacts short words for the rest of the
  conversation, and a message that holds a secret takes up to twice as long. `dev` counts are unchanged
  ([#230](https://github.com/yosrkharrat/Nona/issues/230)).
- `detection.phone_regions` in `nona.yaml`: the countries whose national phone formats are read, `[TN, FR]`
  by default. A UK number written `020 7946 0958` is masked once `GB` is listed. A number written `+44 …` was
  already found whatever the regions; one written `0044 …` is read when a listed region dials abroad with 00.
  Each region added is another pass over the message and makes more digit runs read as a phone. Only the
  default is measured: with some regions added, a few texts with values glued or next to each other lose
  digits that the default masks ([#228](https://github.com/yosrkharrat/Nona/issues/228)).
- `nona bench --systems gliner,gliner-structured`: the NER model as a baseline, alone and with Nona's
  structured recognizers, and a page that takes Nona apart on `dev` to show what its own layers add to the
  model ([results/layers](results/layers/README.md),
  [#223](https://github.com/yosrkharrat/Nona/issues/223)).
- A kit for people outside the project to write benchmark conversations: a plain-text format with the
  personal data marked inline (`[Sami Trabelsi](PERSON)`), `python -m nona.bench.outside` to check and convert
  a writer's file, and a writer's guide ([bench/data/outside](bench/data/outside/README.md),
  [#226](https://github.com/yosrkharrat/Nona/issues/226)). No conversation and no number from it yet.

### Changed
- The results table gives a 95% interval next to the leak rate and the held-out names rate:
  `8.4% (41/487) [6.3, 11.2]`. It is a Wilson score interval computed from the published counts; nothing was
  measured again ([#221](https://github.com/yosrkharrat/Nona/issues/221)).

### Fixed
- A value followed by a combining mark and a digit (`fe80::\u03011`, `10.0.0.1\u03012`, an IBAN) was masked
  without that digit, so its placeholder was followed by it and read back as another number:
  `IP_ADDRESS_1` + `1` = `IP_ADDRESS_11`. With 11 addresses issued, restore wrote the 11th one in place of the
  user's. A structured value's placeholder (IP, IBAN, CIN, phone, card, e-mail, RIB) is now never followed by a
  digit: the value takes in the digits right after it, and its form without them still propagates
  ([#150](https://github.com/yosrkharrat/Nona/issues/150)). Names aren't widened: one ending in an uncomposable
  mark glued to digits keeps the old behaviour, not restored, or restored as another person once that many are
  issued ([#205](https://github.com/yosrkharrat/Nona/issues/205)).
  Nothing reached the upstream unmasked; dev counts are unchanged.
- A Tunisian ID number (CIN) was sent unmasked when the words of its two-word cue were split by more than one
  space, a tab or a line break (`identity  card 07311842`, `national` / `id` on two lines), an invisible
  character (zero-width space, soft hyphen) or a hyphen (`ID-card`), or when a dotted cue had spaces around its
  dots (`C. I. N.`, `ب. ت. و`). These spellings are cues now, and a longer cue no longer hides a shorter one
  inside it: in `National ID card number of holder 07311842`, `id card` counts from `id`
  ([#104](https://github.com/yosrkharrat/Nona/issues/104)). Dev counts are unchanged.
- A CIN glued to its cue, or joined to it by one `-`, `_`, `.` or `/`, was sent unmasked: `cin12345678`,
  `CIN-07311842`, `c.i.n.07311842`. So was an IBAN glued to the word `iban`, in whole (`ibanNL91ABNA…`) or in
  part (`ibanTN59 1000 6035 …` went out as `ibanTN59 RIB_1`). Both are masked now, with the result a space would
  give: `cin22123456` is a CIN, not a phone, and in `CIN-07311842 facture 22123456` the number labelled as an
  invoice is left as it is ([#107](https://github.com/yosrkharrat/Nona/issues/107), first part). Dev counts are
  unchanged.
- An e-mail with one to three digits glued to its end, and nothing after them (`sami.trabelsi@gmail.com2`), was
  sent with only its first name masked. A Tunisian RIB after `_` written as 2 digits, then 3 (`rib_08 006 …`),
  was sent in clear. Both are masked now, the digits with the e-mail; after a longer domain (`x@yahoo.co.uk2`),
  its end is still sent ([#107](https://github.com/yosrkharrat/Nona/issues/107), second part). Dev counts are
  unchanged.
- A phone right before or after another number (a card, an IBAN, a RIB, a CIN, an IP address), with only spaces or
  a dash between them, was sent in clear: `iban TN59 … 8831 22 123 456`, `tel 22123456-4242 …`. It is masked now
  ([#107](https://github.com/yosrkharrat/Nona/issues/107), third part). Dates that read as a phone on their own
  ([#105](https://github.com/yosrkharrat/Nona/issues/105)) now do next to another number too. Dev counts are
  unchanged.
- Two phones joined by a dash with no space (`98100004-22123457`, `98 100 004-22 123 457`) were both sent in
  clear. They are masked now ([#107](https://github.com/yosrkharrat/Nona/issues/107), fourth part), except when
  both read as dates (`20251201-20251231`), when one has dashes or parentheses of its own, or when a grouped one
  has another number beside it (`98 100 004-22 123 457 34 rue X`). Dev counts are unchanged.
- A CIN joined to another number of 8 digits or more by a dash (`CIN 07311842-22123456`, `22 123 456-07311842
  CIN`) was sent in clear, and often the other number too. Both are masked now, with the result a space would
  give, except between two dates (`carte du 20251201-20251231`). In `CIN 07311842-22 123 456`, `07311842-22` was
  masked as a French phone and `123 456` was sent: the CIN and the phone are now masked each on its own, unless
  a third number follows (`CIN 07311842-22 123 456 34 rue X`). Still sent: a CIN joined by a dash to a shorter
  number, a date with slashes or a phone with dashes of its own (`CIN 07311842-2020`,
  `CIN 07311842-22-123-456`), or to any number by `.`, `,` or `/`
  ([#208](https://github.com/yosrkharrat/Nona/issues/208)). Dev counts are unchanged.
- A CIN right after a dash was sent in clear even when the dash joined it to nothing: a list with no space
  after the dash (`Mes CIN :`, then `-07311842` on its own line), `CIN : -07311842`, `CIN (-07311842)`. So was
  one joined to its cue by two or three dashes (`CIN--07311842`). Both are masked now, as in a list with `- `,
  `*` or `•`. A dash after a letter or a digit still joins (`A-12345678`, `2024-12345678`), but not after
  letters that follow 4 digits or more (`2024A-12345678`). As after `- `, any 8 digits after such a dash near
  a cue count as a CIN: a phone (`tel :`, then `-22123456`), an order number or a negative amount near `carte`
  (`carte, commande -24176705`) ([#208](https://github.com/yosrkharrat/Nona/issues/208)). Dev counts are
  unchanged.
- Half of a card was sent in clear when it was grouped 8 + 8 with letters or a typed placeholder glued to its
  end, and its first half read as a phone: after an order word (`ref 43242211 57438030abc` gave `ref 43242211
  PHONE_1abc`), or when the second half was no phone (`43242211 10000000abc`). The whole card is redacted now
  ([#217](https://github.com/yosrkharrat/Nona/issues/217)). When both halves read as phones and nothing is in
  clear, they are still masked as two phones. Dev counts are unchanged.
- A card or a Tunisian RIB glued to an order word (`ref4242424242424242`, `commande4242 4242 4242 4242`,
  `facture10006035…`) was sent in clear, whole. It is masked now, as after a space; an order number glued to
  its word (`commande22123456`) is still left as it is
  ([#219](https://github.com/yosrkharrat/Nona/issues/219)). As after a space, digits that pass the card check
  by chance (1 in 10) are read as a card: an order number and the number next to it, or a long invoice number
  (`facture20251201000127`). With something glued to its end, a card or a RIB was also sent in part when a
  shorter run of its digits passed a checksum by chance (`ref 36939331-23-498-055PERSON_1` gave `ref
  [CARD]-055PERSON_1`); both runs are masked as one now. A RIB masked this way over a card is redacted like
  the card, so it can't be restored. Dev counts are unchanged.

## [0.1.2] - 2026-12-14

### Security
- The inspection API (`/v1/nona/anonymize`) and the `/demo` page also require the `Host` header to be
  `localhost`, a `127.x.x.x` address or `[::1]` (port 1-65535). A web page whose name was rebound to 127.0.0.1
  (DNS rebinding) reached them as a local caller; it now gets the 404
  ([#180](https://github.com/yosrkharrat/Nona/issues/180)).

### Fixed
- Non-streaming answers (and `GET /v1/models`): an error raised while closing the upstream connection after its
  body was read whole (a reset connection, a TLS error) turned that answer into a `500 nona_internal_error`, or
  a `502`. Closing is now best effort, as on the streaming path: the answer that was read goes out
  ([#137](https://github.com/yosrkharrat/Nona/issues/137)).
- One rule for upstream JSON answers, streamed or not ([#138](https://github.com/yosrkharrat/Nona/issues/138)):
  only strings change, every number is written back as the upstream wrote it. Streamed, `1e999` came back as
  `Infinity` (which `JSON.parse` rejects) and `1.10` as `1.1`; not streamed, a body holding `NaN`, `Infinity` or
  `1e999` was restored as text. A stream event nested past Python's stack ended the stream with
  `nona_internal_error`; it is now restored as text. A `message` that is a string is restored on the
  non-streaming path too, as it was when streamed.
- Non-streaming: an answer holding a lone surrogate (`"\ud83d"`) was restored as text, so a value such as
  `O"Brien` was written into the JSON unescaped and the client got JSON it couldn't parse. It is now written as
  JSON, and JSON that can't be read is restored as text with each value escaped
  ([#136](https://github.com/yosrkharrat/Nona/issues/136)).
- `on_image`, documented in 02-api, couldn't be set: `nona.yaml` refused the key and images were always
  refused. It is now a top-level key, `reject` (the default, `422`) or `passthrough` (image parts sent upstream
  as written, URL included, unscanned, with an `images_unscanned` warning at startup)
  ([#186](https://github.com/yosrkharrat/Nona/issues/186)).

## [0.1.1] - 2026-12-10

### Fixed
- The first request after `nona serve` started could fail closed (`504 nona_detector_timeout`): the model's first
  detection is slow, over the 2 s deadline in the image. Detection now runs once on a synthetic text before the
  port opens, logged as a `warmup` event; if a detector fails there, `nona serve` exits with an error instead
  of serving ([#187](https://github.com/yosrkharrat/Nona/issues/187)).
- `nona_requests_total` starts at 0 for every outcome on the chat route, so a first fail-closed request counts
  in `increase()` once Prometheus has scraped the zero (a request before the first scrape still doesn't) (#187).

## [0.1.0] - 2026-12-10

The first release: a local, OpenAI-compatible proxy that pseudonymizes personal data in French, English, Arabic,
Tunisian Darija and Arabizi before it reaches an LLM, and restores it in the answer. Its leak rate is measured on a
frozen synthetic test set and published next to Presidio's and LLM Guard's, failures included.

### Detection and pseudonymization (S1–S4)
- Structured recognizers: email, phone (Tunisian and French numbering), IP, IBAN, RIB and card (checksums), CIN
  (gated by a context word), with a normalizer that keeps an exact offset map.
- Names and places: a gazetteer with Darija and French context cues, and the GLiNER multilingual model
  (`urchade/gliner_multi-v2.1`, pinned; `nona models pull` checks every file's SHA-256), with span cleaning for
  Arabic script and Arabizi.
- Multi-turn entity linking ([ADR-0004](docs/adr/0004-causal-entity-linking.md)): one placeholder per person across
  a conversation, emails linked to the person they spell, look-ahead propagation; a detection cache.
- `Nona.anonymize()` / `restore()`, fail closed when a detector fails ([ADR-0003](docs/adr/0003-fail-closed.md)).

### The proxy (S5–S6)
- `nona serve`: `/v1/chat/completions` and `/v1/models`, configured by `nona.yaml`; every text field of a request
  is scanned (messages, tool calls and results, names, metadata), unknown shapes refused.
- `stream: true`, restored event by event, placeholders cut across chunks included.
- `POST /v1/nona/anonymize` and the `/demo` split-screen page (FR-18), local callers only.
- Observability without personal data ([ADR-0005](docs/adr/0005-observability.md)): OpenTelemetry spans per stage,
  Prometheus `/metrics`, allowlisted JSON logs, and a test that no personal value reaches any of them (FR-19).

### The benchmark (S1, S4, S6–S7)
- `nona bench`: leak rate, over-masking, linking and restoration failure rates, measured on the wire through the
  proxy; a synthetic dataset with a frozen `test` split and a datasheet.
- Presidio and LLM Guard baselines, utility loss on an extraction task, a k6 load test, and the published
  comparison on the frozen `test` split (Nona with NER: 8.4% of direct identifiers leak; the baselines 30–38%).

### Release and supply chain (S0, S8)
- A CPU-only, non-root container image with the benchmarked model inside, checked in CI to give the reference
  `dev` counts on Linux.
- Signed and attested releases from a maintainer-pushed tag ([ADR-0007](docs/adr/0007-release-supply-chain.md),
  amended): PyPI Trusted Publishing, a multi-arch GHCR image signed with cosign, SLSA provenance and CycloneDX
  SBOMs, one approval before anything public. SHA-pinned actions, Dependabot, pip-audit, CodeQL, OpenSSF
  Scorecard.
- A Compose demo: Nona, a mock LLM, a synthetic traffic generator and Grafana (`grafana/otel-lgtm`) with a
  provisioned dashboard; ports on 127.0.0.1 only, no outbound calls.
- The README's *Try it* and *Verify a release*.

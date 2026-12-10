# Security policy

Nona sits in the path of LLM traffic to keep personal data out of it, so a flaw that lets personal data through,
or a compromised release, matters more here than in most tools.

## Reporting a vulnerability

Please report it privately through GitHub: **[Report a vulnerability](https://github.com/yosrkharrat/Nona/security/advisories/new)**
(the *Security* tab → *Report a vulnerability*). Don't open a public issue, and don't put real personal data in the
report: describe the input with made-up values.

Nona is maintained by one person in their spare time. You'll get an answer within a week; a fix and an advisory
follow as fast as the issue allows, and you're credited unless you'd rather not be.

## What counts

- Personal data that reaches the upstream LLM when Nona's own rules say it should have been masked, in a way
  that isn't just a detection miss of the kind the published leak rate already measures (for example, a request
  shape that skips scanning, or a restore step that exposes values to the wrong party).
- Personal data in Nona's logs, traces or metrics (FR-19, ADR-0005).
- The inspection API (`/v1/nona/anonymize`) or the demo page (`/demo`) answering a caller that isn't local,
  except behind a reverse proxy on the same machine that adds no forwarding header (documented: turn
  `server.inspection_api` off there).
- Anything that would let someone publish, sign or attest a release that didn't come from a tag on `main` through
  `.github/workflows/release.yml` (ADR-0007).

Not in scope: detection misses that the benchmark already counts (open a normal issue with a synthetic example,
it helps the next version), and the benchmark's baseline environments (`bench/`, including the LLM Guard
environment), which never ship.

## Supported versions

The latest release only (none yet: v0.1.0 is being prepared). From v0.1.0 on, the README's *Verify a release*
shows how to check that what you run was built by this repository's release workflow.

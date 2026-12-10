# Compose demo: Nona with Grafana

Nona, a mock LLM and Grafana's all-in-one observability image ([`grafana/otel-lgtm`](https://github.com/grafana/docker-otel-lgtm):
Grafana, Prometheus, Tempo) on your machine. No API key: the mock answers by quoting what it received, so you see
placeholders go up and your own words come back. A small generator sends synthetic chats so the dashboard has data.

```bash
cd deploy/compose/observability
cp .env.example .env
docker compose up -d        # the first run builds Nona's image from this checkout (a few minutes, ~1.3 GB)
```

- **Grafana**: <http://127.0.0.1:3000> → Dashboards → *Nona*: requests by outcome, Nona's overhead (p50/p95), time
  per pipeline stage, masked entities by type and by detector, the detection cache, and recent traces (one span
  per stage). No panel, label or trace attribute holds personal data (ADR-0005).
- **Nona**: <http://127.0.0.1:8787/v1>, OpenAI-compatible. Try it:

  ```bash
  curl -s http://127.0.0.1:8787/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"model":"demo","messages":[{"role":"user","content":"Appelle Camille Martin au 22 123 456"}]}'
  ```

  The mock saw `Appelle PERSON_1 au PHONE_1`; you get your words back.

Every port is published on 127.0.0.1 only. The `/demo` page doesn't answer through Docker's port mapping (the
caller isn't loopback there): run `nona serve` on your machine for it.

## With a real provider

In `.env`, empty `COMPOSE_PROFILES` (no mock, no synthetic traffic) and set `NONA_UPSTREAM`, for example
`https://api.openai.com/v1`. Then `docker compose up -d` and point your own client at `http://127.0.0.1:8787/v1`
with your key in its `Authorization` header. Nona forwards that header and never stores it. The traffic generator
refuses to run against anything but the mock, so it never spends your credits.

## Stop and clean up

```bash
docker compose down
docker image rm ghcr.io/yosrkharrat/nona:0.0.1 grafana/otel-lgtm:0.41.1   # ~3 GB back
```

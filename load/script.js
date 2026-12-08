// The load test's k6 script (#164, docs/superpowers/specs/2026-12-08-s7-load-design.md §4.1, §4.4).
// Run by `python -m nona.bench.load`, which sets:
//   DATA     JSON file: one list per client, of chats, of user messages
//   TARGET   base URL of the proxy or the mock (no /v1)
//   CLIENTS  number of virtual users; each walks its own chats
//   SUMMARY  where handleSummary writes k6's summary as JSON
// Each client sends a chat's messages one after another, with the chat's history: on 200 the reply it got is
// kept as the assistant turn; after an error nothing is added, so the user message stays without a reply.

import http from "k6/http";
import { SharedArray } from "k6/data";
import { Counter, Trend } from "k6/metrics";

const clients = new SharedArray("clients", () => JSON.parse(open(__ENV.DATA)));
const target = __ENV.TARGET;

const okDuration = new Trend("ok_duration", true);
const serverOverhead = new Trend("server_overhead_ms");
const status200 = new Counter("status_200");
const status503 = new Counter("status_503");
const status504 = new Counter("status_504");
const statusOther = new Counter("status_other");
const transportErrors = new Counter("transport_errors");

export const options = {
  scenarios: {
    chats: {
      executor: "per-vu-iterations",
      vus: Number(__ENV.CLIENTS),
      iterations: 1,
      maxDuration: "60m",
    },
  },
  summaryTrendStats: ["med", "p(95)", "count"],
};

export default function () {
  const chats = clients[__VU - 1];
  for (const chat of chats) {
    const messages = [];
    for (const text of chat) {
      messages.push({ role: "user", content: text });
      const res = http.post(
        `${target}/v1/chat/completions`,
        JSON.stringify({ model: "load", messages: messages }),
        { headers: { "Content-Type": "application/json" }, timeout: "120s" },
      );
      if (res.status === 200) {
        status200.add(1);
        okDuration.add(res.timings.duration);
        const overhead = res.headers["X-Nona-Overhead-Ms"];
        if (overhead !== undefined) {
          serverOverhead.add(Number(overhead));
        }
        messages.push({ role: "assistant", content: res.json("choices.0.message.content") });
      } else if (res.status === 0) {
        transportErrors.add(1);
      } else if (res.status === 503) {
        status503.add(1);
      } else if (res.status === 504) {
        status504.add(1);
      } else {
        statusOther.add(1);
      }
    }
  }
}

export function handleSummary(data) {
  const ok = data.metrics.status_200 ? data.metrics.status_200.values.count : 0;
  return {
    [__ENV.SUMMARY]: JSON.stringify(data),
    stdout: `${__ENV.CLIENTS} clients: ${ok} ok of ${data.metrics.http_reqs ? data.metrics.http_reqs.values.count : 0}\n`,
  };
}

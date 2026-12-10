// The split-screen page (FR-18). Sends what you type to this Nona's inspection API and shows what an LLM would
// receive. The response is inserted as text nodes only, and placeholders are found in the returned text (never
// through character offsets: Python counts code points, JavaScript counts UTF-16 units).
"use strict";

const EXAMPLES = {
  fr: "Bonjour, c'est Camille Martin. Rappelez-moi au 22 123 456 ou écrivez à camille.martin@example.com.",
  arabizi: "3andi rendez-vous m3a Sami Trabelsi ghodwa, a3tih 22 123 456 w ab3athli mail 3la sami.t@example.com",
  darija: "عيّط لسامي على 98 765 432 غدوة الصباح، و قلّو مريم تستنى فيه",
  mixed: "Salut Rim, l'IBAN de Mehdi c'est TN59 1000 6035 1835 9847 8831, w numrou 22 123 456 si besoin.",
};
const DELAY_MS = 300;

const input = document.getElementById("input");
const output = document.getElementById("output");
const found = document.getElementById("found");
const status = document.getElementById("status");
let timer = null;
let inFlight = null;

function typeClass(type) {
  return "t-" + String(type).replace(/[^A-Z_]/g, "");
}

// Split `text` on every placeholder Nona returned (longest first, so PERSON_10 wins over PERSON_1) and mark each.
function render(text, entities) {
  const kinds = new Map();
  for (const entity of entities) {
    kinds.set(String(entity.placeholder), String(entity.type));
  }
  const placeholders = [...kinds.keys()].sort((a, b) => b.length - a.length);
  output.replaceChildren();
  let rest = String(text);
  while (rest.length > 0) {
    let at = -1;
    let hit = "";
    for (const placeholder of placeholders) {
      const i = rest.indexOf(placeholder);
      if (i !== -1 && (at === -1 || i < at)) {
        at = i;
        hit = placeholder;
      }
    }
    if (at === -1) {
      output.append(document.createTextNode(rest));
      break;
    }
    if (at > 0) {
      output.append(document.createTextNode(rest.slice(0, at)));
    }
    const mark = document.createElement("mark");
    mark.className = typeClass(kinds.get(hit));
    mark.textContent = hit;
    output.append(mark);
    rest = rest.slice(at + hit.length);
  }
  found.replaceChildren();
  const listed = new Set();
  for (const entity of entities) {
    const key = String(entity.placeholder);
    if (listed.has(key)) {
      continue;
    }
    listed.add(key);
    const item = document.createElement("li");
    const mark = document.createElement("mark");
    mark.className = typeClass(entity.type);
    mark.textContent = key;
    item.append(mark, document.createTextNode(" " + String(entity.type).toLowerCase() + ", found by " + String(entity.detector)));
    found.append(item);
  }
}

function clear(message) {
  output.replaceChildren();
  found.replaceChildren();
  status.textContent = message;
}

// One rule for overlapping edits: a request that was aborted (a newer edit took over) never touches the page.
async function update() {
  const text = input.value;
  if (inFlight) {
    inFlight.abort();
    inFlight = null;
  }
  if (text.trim() === "") {
    clear("");
    return;
  }
  const controller = new AbortController();
  inFlight = controller;
  status.textContent = "Masking…";
  try {
    const response = await fetch("/v1/nona/anonymize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
      signal: controller.signal,
    });
    const body = await response.json().catch(() => null);
    if (controller.signal.aborted) {
      return;
    }
    if (body === null) {
      clear("The answer couldn't be read (" + String(response.status) + ").");
    } else if (!response.ok) {
      clear("Nona refused: " + String(body?.error?.message ?? response.status));
    } else if (typeof body.text !== "string") {
      clear("The answer couldn't be read (" + String(response.status) + ").");
    } else {
      const entities = Array.isArray(body.entities) ? body.entities : [];
      render(body.text, entities.filter((e) => e !== null && typeof e === "object"));
      status.textContent = "";
    }
  } catch (error) {
    if (!controller.signal.aborted) {
      clear("Can't reach Nona.");
    }
  } finally {
    if (inFlight === controller) {
      inFlight = null;
    }
  }
}

function schedule() {
  clearTimeout(timer);
  if (inFlight) {
    inFlight.abort(); // its answer would be for older text
    inFlight = null;
  }
  status.textContent = "Masking…";
  timer = setTimeout(update, DELAY_MS);
}

input.addEventListener("input", schedule);
for (const button of document.querySelectorAll("[data-example]")) {
  button.addEventListener("click", () => {
    clearTimeout(timer); // a debounce pending from typing would resend the same text
    input.value = EXAMPLES[button.dataset.example] ?? "";
    input.focus();
    update();
  });
}

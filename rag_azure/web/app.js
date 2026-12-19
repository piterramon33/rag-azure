// Talks to the same-origin API. All server text is inserted with textContent, never as HTML.
"use strict";

const $ = (id) => document.getElementById(id);
const KEY_STORE = "rag-azure.api-key"; // sessionStorage: gone when the tab closes

function el(tag, attrs = {}, text) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text !== undefined) node.textContent = text;
  return node;
}

async function loadStatus() {
  const status = $("status");
  try {
    const res = await fetch("/health");
    if (!res.ok) throw new Error(res.status);
    const h = await res.json();
    status.textContent = "";
    status.append(
      "Index ", el("code", {}, h.search_backend),
      " · embeddings ", el("code", {}, h.embedding_provider),
      " · answers ", el("code", {}, h.model_provider),
    );
    if (h.reranker && h.reranker !== "none") status.append(" \u00b7 reranker ", el("code", {}, h.reranker));
  } catch {
    status.textContent = "The API did not answer /health.";
  }
}

function showNotice(message) {
  const notice = $("notice");
  notice.textContent = message;
  notice.hidden = false;
}

function flash(n) {
  const card = document.getElementById(`source-${n}`);
  if (!card) return;
  card.scrollIntoView({ behavior: "smooth", block: "nearest" });
  card.classList.remove("flash");
  void card.offsetWidth; // restart the highlight
  card.classList.add("flash");
  setTimeout(() => card.classList.remove("flash"), 1600);
}

// The only Markdown rendered: **bold**. Everything else stays plain text.
function appendInline(parent, text) {
  const parts = text.split(/\*\*(.+?)\*\*/g);
  parts.forEach((part, i) => {
    if (part) parent.append(i % 2 ? el("strong", {}, part) : part);
  });
}

const squash = (s) => s.replace(/\*\*/g, "").replace(/\s+/g, " ").trim();

// Paragraphs split on blank lines; hard-wrapped lines joined; "## Heading" shown bold.
// If `quote` appears verbatim in a paragraph, it is wrapped in <mark>.
function renderPassage(parent, text, quote) {
  for (const block of text.split(/\n\s*\n/)) {
    const line = squash(block);
    if (!line) continue;
    const p = el("p");
    const heading = line.match(/^#{1,6}\s+(.*)$/);
    if (heading) {
      p.append(el("strong", {}, heading[1]));
    } else {
      const at = quote ? line.indexOf(quote) : -1;
      if (at < 0) {
        appendInline(p, block.replace(/\s+/g, " ").trim());
      } else {
        p.append(line.slice(0, at), el("mark", {}, quote), line.slice(at + quote.length));
      }
    }
    parent.append(p);
  }
}

// "Text [1] more [2]." -> text nodes and buttons that jump to the cited passage.
function renderAnswer(text, cited) {
  const answer = $("answer");
  answer.textContent = "";
  let last = 0;
  for (const m of text.matchAll(/\[(\d+)\]/g)) {
    appendInline(answer, text.slice(last, m.index));
    const n = Number(m[1]);
    if (cited.has(n)) {
      const btn = el("button", { type: "button", class: "cite", "aria-label": `Show source ${n}` }, String(n));
      btn.addEventListener("click", () => flash(n));
      answer.append(btn);
    } else {
      answer.append(m[0]);
    }
    last = m.index + m[0].length;
  }
  appendInline(answer, text.slice(last));
}

function renderSources(citations, answerText) {
  // An extractive answer quotes its passage; the quote is highlighted there.
  const quote = squash(answerText.replace(/\[\d+\]/g, ""));
  const list = $("sources");
  list.textContent = "";
  if (!citations.length) {
    list.append(el("li", { class: "empty" }, "No passage was cited."));
    return;
  }
  for (const c of citations) {
    const item = el("li", { class: "source", id: `source-${c.n}` });
    const head = el("header");
    head.append(el("span", { class: "n" }, `[${c.n}]`), el("span", { class: "file" }, c.source));
    const where = [c.page ? `page ${c.page}` : null, `score ${c.score.toFixed(3)}`].filter(Boolean).join(" · ");
    head.append(el("span", { class: "where" }, where));
    item.append(head);
    renderPassage(item, c.text, quote.length > 12 ? quote : "");
    list.append(item);
  }
}

function renderResult(data) {
  const meta = $("meta");
  meta.textContent = "";
  meta.append(
    el("span", { class: `tag ${data.grounded ? "ok" : "bad"}` }, data.grounded ? "grounded" : "not grounded"),
    el("span", { class: "tag" }, data.mode),
    el("span", { class: "tag" }, `${Math.round(data.latency_ms)} ms`),
  );
  renderAnswer(data.answer, new Set(data.citations.map((c) => c.n)));
  renderSources(data.citations, data.answer);
  $("result").hidden = false;
  if (!data.citations.length) {
    showNotice("The documents do not answer this. If every question ends here, the index may be empty: build it with POST /ingest (see API docs).");
  }
}

async function errorMessage(res) {
  let detail = "";
  try {
    const body = await res.json();
    detail = typeof body.detail === "string" ? body.detail : "";
  } catch { /* not JSON */ }
  switch (res.status) {
    case 401:
      $("key-box").open = true;
      $("api-key").focus();
      return "This server needs an API key. Enter it in the API key field and ask again.";
    case 403:
      return `The server refuses queries: ${detail || "forbidden"}.`;
    case 422:
      return "The question was rejected: it must be 1 to 2000 characters, with 1 to 20 passages.";
    case 429: {
      const wait = res.headers.get("Retry-After");
      return `Too many questions right now. Try again${wait ? ` in ${wait} s` : " shortly"}.`;
    }
    default:
      return `The server answered ${res.status}${detail ? `: ${detail}` : ""}.`;
  }
}

async function ask(event) {
  event.preventDefault();
  const question = $("question").value.trim();
  if (!question) return;
  const form = new FormData($("ask"));
  const key = $("api-key").value.trim();
  if (key) sessionStorage.setItem(KEY_STORE, key); else sessionStorage.removeItem(KEY_STORE);

  const headers = { "content-type": "application/json" };
  if (key) headers["X-API-Key"] = key;
  const submit = $("submit");
  submit.disabled = true;
  submit.textContent = "Asking…";
  $("notice").hidden = true;
  try {
    const res = await fetch("/query", {
      method: "POST",
      headers,
      body: JSON.stringify({ question, mode: form.get("mode"), top_k: Number(form.get("top_k")) || undefined }),
    });
    if (!res.ok) {
      $("result").hidden = true;
      showNotice(await errorMessage(res));
      return;
    }
    renderResult(await res.json());
  } catch {
    $("result").hidden = true;
    showNotice("Could not reach the API.");
  } finally {
    submit.disabled = false;
    submit.textContent = "Ask";
  }
}

document.addEventListener("DOMContentLoaded", () => {
  $("api-key").value = sessionStorage.getItem(KEY_STORE) || "";
  $("ask").addEventListener("submit", ask);
  $("question").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      $("ask").requestSubmit();
    }
  });
  for (const btn of document.querySelectorAll("#examples button")) {
    btn.addEventListener("click", () => {
      $("question").value = btn.textContent;
      $("ask").requestSubmit();
    });
  }
  loadStatus();
});

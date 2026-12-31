from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from src.agent import run_agent
from src.db import init_db, seed_orders
from src.ingest import crawl_and_ingest

app = FastAPI(title="Support Agent over Real Help Docs")


class ChatRequest(BaseModel):
    question: str
    search_mode: str = "hybrid"


@app.on_event("startup")
def on_startup() -> None:
    init_db()
    seed_orders()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ingest")
def ingest() -> dict[str, int]:
    count = crawl_and_ingest()
    return {"chunks_ingested": count}


@app.post("/chat")
def chat(req: ChatRequest) -> dict:
    return run_agent(req.question, search_mode=req.search_mode)


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Support Agent</title>
  <style>
    body {
      font-family: system-ui, sans-serif;
      max-width: 720px;
      margin: 2rem auto;
      padding: 0 1rem;
    }
    #chat {
      border: 1px solid #ddd;
      border-radius: 8px;
      padding: 1rem;
      min-height: 320px;
      margin-bottom: 1rem;
    }
    .msg { margin: 0.75rem 0; }
    .user { font-weight: 600; }
    .badge {
      display: inline-block;
      background: #fef3c7;
      color: #92400e;
      padding: 2px 8px;
      border-radius: 4px;
      font-size: 0.8rem;
    }
    form { display: flex; gap: 0.5rem; }
    input { flex: 1; padding: 0.6rem; border: 1px solid #ccc; border-radius: 6px; }
    button {
      padding: 0.6rem 1.2rem;
      border: none;
      background: #111827;
      color: #fff;
      border-radius: 6px;
      cursor: pointer;
    }
  </style>
</head>
<body>
  <h2>Support Agent over Real Help Docs</h2>
  <div id="chat"></div>
  <form id="form">
    <input id="q" placeholder="Ask a question or check order 1042..." required />
    <button type="submit">Send</button>
  </form>
  <script>
    const chat = document.getElementById('chat');
    const form = document.getElementById('form');
    const input = document.getElementById('q');
    form.onsubmit = async (e) => {
      e.preventDefault();
      const q = input.value.trim();
      if (!q) return;
      chat.innerHTML += `<div class="msg user">You: ${q}</div>`;
      input.value = '';
      const res = await fetch('/chat', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({question: q})
      });
      const data = await res.json();
      const badge = data.handed_off ? '<span class="badge">Handed off to human</span> ' : '';
      const links = (data.citations || [])
        .map(c => `<a href="${c.url}" target="_blank">[${c.id}] ${c.section}</a>`)
        .join(' ');
      chat.innerHTML += `<div class="msg">${badge}Agent: ${data.answer}`
        + `<br/><small>${links} (${data.latency_ms} ms)</small></div>`;
    };
  </script>
</body>
</html>"""


import re
import time
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

import httpx
from bs4 import BeautifulSoup
from markdownify import markdownify as md
from sentence_transformers import SentenceTransformer

from src.config import settings
from src.db import get_conn, init_db, seed_orders

_embedder: SentenceTransformer | None = None


def get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(settings.embedding_model)
    return _embedder


def embed_text(text: str) -> list[float]:
    return get_embedder().encode(text, normalize_embeddings=True).tolist()


def chunk_markdown_by_heading(url: str, title: str, markdown: str) -> list[dict[str, str]]:
    """Split Markdown by headings while preserving the section path."""
    chunks: list[dict[str, str]] = []
    heading_stack: list[tuple[int, str]] = []
    current_lines: list[str] = []

    def flush() -> None:
        body = "\n".join(current_lines).strip()
        if len(body) < 40:
            return
        section = " > ".join([title] + [h[1] for h in heading_stack]) if heading_stack else title
        chunks.append({"url": url, "section": section, "content": body[:2000]})

    for line in markdown.splitlines():
        match = re.match(r"^(#{1,4})\s+(.+)$", line.strip())
        if match:
            flush()
            current_lines = []
            level = len(match.group(1))
            heading = match.group(2).strip()
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, heading))
        else:
            current_lines.append(line)

    flush()
    return chunks


def crawl_and_ingest(base_url: str | None = None, max_pages: int | None = None) -> int:
    """Politely crawl public help docs, chunk by heading, embed, and store in pgvector."""
    init_db()
    seed_orders()

    start_url = base_url or settings.docs_base_url
    limit = max_pages or settings.max_pages
    parsed_base = urlparse(start_url)

    rp = RobotFileParser()
    rp.set_url(f"{parsed_base.scheme}://{parsed_base.netloc}/robots.txt")
    try:
        rp.read()
    except Exception:
        pass

    visited: set[str] = set()
    queue: list[str] = [start_url]
    all_chunks: list[dict[str, str]] = []

    with httpx.Client(timeout=15.0, follow_redirects=True) as client:
        while queue and len(visited) < limit:
            url = queue.pop(0).split("#")[0].rstrip("/") + "/"
            if url in visited or not url.startswith(start_url):
                continue
            if rp.default_entry and not rp.can_fetch("*", url):
                continue

            visited.add(url)
            try:
                resp = client.get(url)
                if resp.status_code != 200 or "text/html" not in resp.headers.get(
                    "content-type", ""
                ):
                    continue
            except Exception:
                continue

            soup = BeautifulSoup(resp.text, "html.parser")
            title = soup.title.string.strip() if soup.title and soup.title.string else url
            main = soup.find("main") or soup.find("article") or soup.body
            if main:
                markdown = md(str(main), heading_style="ATX")
                all_chunks.extend(chunk_markdown_by_heading(url, title, markdown))

            for a in soup.find_all("a", href=True):
                next_url = urljoin(url, a["href"]).split("#")[0]
                if next_url.startswith(start_url) and next_url not in visited:
                    queue.append(next_url)

            time.sleep(settings.crawl_delay_seconds)

    if not all_chunks:
        return 0

    embedder = get_embedder()
    texts = [f"{c['section']}\n{c['content']}" for c in all_chunks]
    vectors = embedder.encode(texts, normalize_embeddings=True, batch_size=32).tolist()

    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("TRUNCATE TABLE chunks RESTART IDENTITY;")
            for chunk, vec in zip(all_chunks, vectors):
                cur.execute(
                    """
                    INSERT INTO chunks (url, section, content, embedding)
                    VALUES (%s, %s, %s, %s);
                    """,
                    (chunk["url"], chunk["section"], chunk["content"], vec),
                )
        conn.commit()

    return len(all_chunks)


if __name__ == "__main__":
    count = crawl_and_ingest()
    print(f"Ingested {count} chunks from {settings.docs_base_url}")


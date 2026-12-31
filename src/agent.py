import re
import time
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from src.config import settings
from src.db import get_conn, hybrid_search, vector_search
from src.ingest import embed_text

SENSITIVE_PATTERNS = re.compile(
    r"\b(delete my account|legal|lawsuit|gdpr|hacked|security breach|"
    r"talk to a human|speak to someone|real person|refund.*\$\d{3,})\b",
    re.IGNORECASE,
)


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    retrieved_chunks: list[dict[str, Any]]
    best_score: float
    handed_off: bool
    used_order_lookup: bool


def get_llm():
    provider = settings.llm_provider.lower()
    if provider == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(model=settings.groq_model, api_key=settings.groq_api_key, temperature=0)
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=settings.gemini_model, google_api_key=settings.gemini_api_key, temperature=0
        )
    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=settings.ollama_model, base_url=settings.ollama_base_url, temperature=0
    )


def create_tools(search_mode: str = "hybrid"):
    @tool
    def search_docs(query: str) -> str:
        """Search the product help docs. Returns chunks with [id], section, url, and content."""
        vec = embed_text(query)
        rows = (
            hybrid_search(query, vec, top_k=5)
            if search_mode == "hybrid"
            else vector_search(vec, top_k=5)
        )
        if not rows:
            return "No relevant documentation found."
        formatted = []
        for r in rows:
            score = r.get("vec_score", r.get("score", 0.0))
            formatted.append(
                f"[{r['id']}] (score={score:.3f}) {r['section']} | {r['url']}\n{r['content']}"
            )
        return "\n\n---\n\n".join(formatted)

    @tool
    def lookup_order(order_id: str) -> str:
        """Look up a customer's order by order_id (e.g. '1042')."""
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT order_id, plan, status, amount_cents, renewal_date "
                    "FROM orders WHERE order_id = %s;",
                    (order_id.strip(),),
                )
                row = cur.fetchone()
        if not row:
            return f"Order {order_id} not found."
        return (
            f"Order {row['order_id']}: plan={row['plan']}, status={row['status']}, "
            f"amount=${row['amount_cents'] / 100:.2f}, renewal_date={row['renewal_date']}"
        )

    @tool
    def hand_off(question: str, reason: str, context: str) -> str:
        """Hand off the conversation to a human support agent and create a ticket."""
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO tickets (question, reason, context) "
                    "VALUES (%s, %s, %s) RETURNING id;",
                    (question, reason, context),
                )
                ticket_id = cur.fetchone()["id"]
            conn.commit()
        return (
            f"Created support ticket #{ticket_id} for human review. "
            f"Reason: {reason}"
        )

    return [search_docs, lookup_order, hand_off]


SYSTEM_PROMPT = (
    "You are a helpful, accurate customer support agent. "
    "You have three tools: search_docs, lookup_order, and hand_off.\n"
    "Rules:\n"
    "1. For product questions, ALWAYS call search_docs first. "
    "Cite every claim using [chunk_id] (e.g. [12]).\n"
    "2. For order, billing, or charge questions with an order ID, call lookup_order.\n"
    "3. If the docs don't answer the question, retrieval scores are low, or the user asks "
    "for a human or sensitive action (account deletion, legal, large refunds), call hand_off.\n"
    "4. Never invent policies or order details."
)


def build_graph(search_mode: str = "hybrid"):
    tools = create_tools(search_mode=search_mode)
    llm_with_tools = get_llm().bind_tools(tools)
    tool_node = ToolNode(tools)

    def agent_node(state: AgentState) -> dict[str, Any]:
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}

    def should_continue(state: AgentState) -> str:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tools"
        return END

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)
    graph.set_entry_point("agent")
    graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")
    return graph.compile()


def _resolve_citations(text: str) -> tuple[str, list[dict[str, str]]]:
    """Turn [chunk_id] citations into clickable markdown links and return citation metadata."""
    ids = [int(m) for m in re.findall(r"\[(\d+)\]", text)]
    if not ids:
        return text, []

    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT id, url, section FROM chunks WHERE id = ANY(%s);", (ids,))
            rows = {r["id"]: r for r in cur.fetchall()}

    citations: list[dict[str, str]] = []
    seen: set[int] = set()
    for cid in ids:
        if cid in rows and cid not in seen:
            seen.add(cid)
            r = rows[cid]
            citations.append({"id": str(cid), "url": r["url"], "section": r["section"]})
            text = text.replace(f"[{cid}]", f"[[{cid}]]({r['url']})")
    return text, citations


def run_agent(question: str, search_mode: str = "hybrid") -> dict[str, Any]:
    """Run the support agent with sensitive-topic guardrails, citation checks, and timing."""
    start = time.perf_counter()

    if SENSITIVE_PATTERNS.search(question):
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO tickets (question, reason, context) "
                    "VALUES (%s, %s, %s) RETURNING id;",
                    (question, "sensitive_topic_or_human_requested", "Pre-flight guardrail"),
                )
                ticket_id = cur.fetchone()["id"]
            conn.commit()
        return {
            "answer": (
                f"I'm not sure I can handle this directly—let me get a human to help "
                f"(Ticket #{ticket_id})."
            ),
            "citations": [],
            "handed_off": True,
            "latency_ms": round((time.perf_counter() - start) * 1000, 1),
        }

    callbacks = []
    if settings.langfuse_public_key and settings.langfuse_secret_key:
        from langfuse.callback import CallbackHandler

        callbacks.append(
            CallbackHandler(
                public_key=settings.langfuse_public_key,
                secret_key=settings.langfuse_secret_key,
                host=settings.langfuse_host,
            )
        )

    app = build_graph(search_mode=search_mode)
    try:
        result = app.invoke(
            {
                "messages": [HumanMessage(content=question)],
                "retrieved_chunks": [],
                "best_score": 0.0,
                "handed_off": False,
                "used_order_lookup": False,
            },
            config={"recursion_limit": settings.max_agent_steps, "callbacks": callbacks},
        )
    except GraphRecursionError:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO tickets (question, reason, context) "
                    "VALUES (%s, %s, %s) RETURNING id;",
                    (question, "max_steps_reached", "Agent hit step limit"),
                )
                ticket_id = cur.fetchone()["id"]
            conn.commit()
        return {
            "answer": (
                f"I'm not able to resolve this quickly—let me get a human to help "
                f"(Ticket #{ticket_id})."
            ),
            "citations": [],
            "handed_off": True,
            "latency_ms": round((time.perf_counter() - start) * 1000, 1),
        }

    final_msg = result["messages"][-1]
    raw_answer = final_msg.content if isinstance(final_msg.content, str) else str(final_msg.content)
    tool_outputs = " ".join(
        str(m.content) for m in result["messages"] if m.type == "tool"
    )
    handed_off = "Created support ticket #" in tool_outputs
    used_order = "Order " in tool_outputs and "plan=" in tool_outputs

    linked_answer, citations = _resolve_citations(raw_answer)

    # Enforce: if it's a doc answer with no valid citation, hand off instead of guessing.
    if not handed_off and not used_order and not citations:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO tickets (question, reason, context) "
                    "VALUES (%s, %s, %s) RETURNING id;",
                    (question, "no_valid_citation", raw_answer[:500]),
                )
                ticket_id = cur.fetchone()["id"]
            conn.commit()
        linked_answer = (
            f"I'm not confident I have a verified source for that—let me get someone "
            f"to help (Ticket #{ticket_id})."
        )
        handed_off = True

    return {
        "answer": linked_answer,
        "citations": citations,
        "handed_off": handed_off,
        "latency_ms": round((time.perf_counter() - start) * 1000, 1),
    }


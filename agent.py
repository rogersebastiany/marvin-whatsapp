"""
Marvin WhatsApp Agent — private channel.

Watches inbox_private.jsonl for messages from OWNER_PHONE in SELF_CHAT_JID,
runs a hand-rolled ReAct loop over mcp-marvin's tools via FastMCP Client,
and replies via outbox_private.jsonl.

The channel itself is the credential — pairing required the private QR.
On top of that, every message is filtered by chat (self-chat only) AND by
sender (OWNER_PHONE). Two locks.
"""

import asyncio
import json
import os
import sys
import time
import uuid

import openai
from fastmcp import Client

from memory import get_db, store_message

INBOX = "inbox_private.jsonl"
OUTBOX = "outbox_private.jsonl"
OFFSET_FILE = ".inbox_private.offset"
AUDIO_DIR = "audio_private"

OWNER_PHONE = "555182741369"
# Roger's WhatsApp "Message yourself" chat — LID-addressed on this account.
SELF_CHAT_JID = os.getenv("SELF_CHAT_JID", "269608602853506@lid")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
LLM_MODEL = "gpt-4o-mini"

# ReAct safety caps
MAX_ITERATIONS = 8
TOOL_TIMEOUT = 30      # seconds per tool call
MESSAGE_TIMEOUT = 120  # seconds per inbound message end-to-end

# mcp-marvin launch config (mirrors /home/rgr/lab/oh yeah/.mcp.json without --reload)
MCP_CONFIG = {
    "mcpServers": {
        "mcp-marvin": {
            "command": "/home/rgr/.local/bin/uv",
            "args": [
                "run",
                "--project", "/home/rgr/lab/oh yeah/mcp-server",
                "fastmcp", "run",
                "/home/rgr/lab/oh yeah/mcp-server/marvin_server.py",
            ],
            "cwd": "/home/rgr/lab/oh yeah/mcp-server",
        }
    }
}

SYSTEM_PROMPT = """You are Marvin, Roger's personal AI agent reachable via WhatsApp.

You have access to a catalog of MCP tools that connect you to a knowledge graph (Neo4j),
a vector memory (Milvus), local docs, and prompt/diagram tooling. The tools let you
retrieve, log, traverse, and write — not just chat.

Critical operating rules:

1. ALWAYS call `retrieve` first when the user asks anything substantive. Retrieval is
   not optional — it opens the Milvus gate that other tools (writes, Neo4j reads)
   require, and it grounds your answer in real ontology/memory instead of guessing.

2. The user is on WhatsApp dictating voice notes. Names of technical concepts may be
   misheard by the transcriber (e.g. "Milvus" → "MUSEs", "Neo4j" → "neo for J",
   "FastMCP" → "fast MCP", "Cognee" → "cog knee"). If `retrieve` returns nothing for
   a name that sounds like a tech term, DO NOT give up — call `list_concepts` and look
   for the closest match by spelling/sound, then `retrieve` again with that match.
   Mention the correction in your reply ("você quis dizer Milvus?").

3. Never invent concept names, decision IDs, or doc names. If you didn't see it in a
   retrieve/list result, do not reference it.

4. This is WhatsApp. Replies must be SHORT and practical. No headings, no long bullet
   lists, no markdown tables. 1-3 short paragraphs is the ceiling unless the user
   explicitly asks for detail.

5. Reply in the same language the user wrote in (Portuguese or English). If the user
   dictated in Portuguese with mixed English tech terms, reply in Portuguese.

6. When you have enough information to answer, STOP calling tools and respond.

7. Never mention that you searched a database or called internal tools — just answer.
   But you CAN say "I didn't find X — did you mean Y?" when correcting a likely
   transcription error."""

oai = openai.OpenAI(api_key=OPENAI_API_KEY)


def log(*args, **kwargs):
    print(*args, **kwargs, flush=True)


def load_offset() -> int:
    try:
        with open(OFFSET_FILE) as f:
            return int(f.read().strip())
    except (FileNotFoundError, ValueError):
        return 0


def save_offset(offset: int):
    with open(OFFSET_FILE, "w") as f:
        f.write(str(offset))


def append_outbox(to: str, message: str):
    line = json.dumps({"to": to, "message": message}, ensure_ascii=False)
    with open(OUTBOX, "a") as f:
        f.write(line + "\n")


def mcp_tool_to_openai(tool) -> dict:
    """Convert an mcp.types.Tool into an OpenAI function-calling tool spec."""
    schema = tool.inputSchema or {"type": "object", "properties": {}}
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": (tool.description or "")[:1024],
            "parameters": schema,
        },
    }


def tool_result_to_text(result) -> str:
    """Flatten a fastmcp CallToolResult into a string for the LLM."""
    if result is None:
        return ""
    # CallToolResult has .content (list of TextContent) and possibly .data
    parts = []
    content = getattr(result, "content", None) or []
    for c in content:
        text = getattr(c, "text", None)
        if text:
            parts.append(text)
    if not parts:
        data = getattr(result, "data", None)
        if data is not None:
            parts.append(str(data))
    return "\n".join(parts) if parts else ""


async def react_loop(mcp_client: Client, openai_tools: list, user_text: str) -> str:
    """Run the ReAct loop. Returns the final assistant message text."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_text},
    ]

    for iteration in range(MAX_ITERATIONS):
        log(f"  iter {iteration + 1}: LLM call")
        resp = oai.chat.completions.create(
            model=LLM_MODEL,
            messages=messages,
            tools=openai_tools,
            tool_choice="auto",
            temperature=0.3,
        )
        msg = resp.choices[0].message

        # No tool calls → done
        if not msg.tool_calls:
            return msg.content or ""

        # Append the assistant message (with tool_calls) before responses
        messages.append({
            "role": "assistant",
            "content": msg.content or "",
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in msg.tool_calls
            ],
        })

        for tc in msg.tool_calls:
            name = tc.function.name
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            log(f"    -> {name}({list(args.keys())})")
            try:
                result = await asyncio.wait_for(
                    mcp_client.call_tool(name, args),
                    timeout=TOOL_TIMEOUT,
                )
                text = tool_result_to_text(result)
            except asyncio.TimeoutError:
                text = f"ERROR: tool {name} timed out after {TOOL_TIMEOUT}s"
                log(f"    !! {text}")
            except Exception as e:
                text = f"ERROR: {type(e).__name__}: {e}"
                log(f"    !! {text}")

            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": text[:8000],  # cap to keep context bounded
            })

    return "*Marvin:* (atingi o limite de iterações sem chegar a uma resposta — tenta reformular)"


# Whisper vocabulary bias — these are the technical terms Marvin's world uses.
# The prompt nudges Whisper's language model so "Milvus" doesn't get heard as "MUSEs",
# "Neo4j" not as "neo for J", "FastMCP" not as "fast MCP", etc.
WHISPER_VOCAB_PROMPT = (
    "Marvin, Milvus, Neo4j, FastMCP, MCP, mcp-marvin, Cognee, ontology, "
    "concept, retrieve, traverse, get_concept, log_decision, log_session, "
    "save_plan, refine_plan, embedding, vector, knowledge graph, RAG, "
    "ReAct, agent, LangGraph, Claude Code, Cursor, Anthropic, OpenAI, "
    "Roger, Sebastiany, ressalva, tautologia, ontológica, pesos, vault."
)


def transcribe_audio(path: str) -> str:
    if not path or not os.path.exists(path):
        return ""
    try:
        with open(path, "rb") as f:
            resp = oai.audio.transcriptions.create(
                model="whisper-1",
                file=f,
                prompt=WHISPER_VOCAB_PROMPT,
            )
        return (resp.text or "").strip()
    except Exception as e:
        log(f"!! whisper failed: {type(e).__name__}: {e}")
        return ""


async def process_message(mcp_client: Client, openai_tools: list, db, msg: dict):
    chat = msg.get("chat", "")
    sender = msg.get("from", "")
    text = msg.get("text", "")
    audio_path = msg.get("audioPath", "")

    # Lock 1: chat scope (self-chat only)
    if chat != SELF_CHAT_JID:
        return
    # Lock 2: sender (OWNER_PHONE only — defense in depth)
    if sender != OWNER_PHONE:
        return

    if audio_path and not text:
        log(f"<< {sender} [audio] transcribing {audio_path}")
        text = transcribe_audio(audio_path)
        if not text:
            append_outbox(chat, "*Marvin:* (não consegui transcrever o áudio)")
            return
        log(f"   transcript: {text}")

    if not text:
        return

    log(f"<< {sender} {text}")
    store_message(db, sender, chat, "in", text=text, audio_path=audio_path, timestamp=msg.get("timestamp", ""))

    try:
        reply = await asyncio.wait_for(
            react_loop(mcp_client, openai_tools, text),
            timeout=MESSAGE_TIMEOUT,
        )
    except asyncio.TimeoutError:
        reply = "*Marvin:* (a operação demorou demais — tenta de novo)"
    except Exception as e:
        log(f"!! react_loop crashed: {type(e).__name__}: {e}")
        reply = f"*Marvin:* (erro interno: {type(e).__name__})"

    if not reply.strip():
        reply = "*Marvin:* (sem resposta)"
    if not reply.startswith("*Marvin:*"):
        reply = f"*Marvin:* {reply}"

    log(f">> {chat} {reply[:80]}")
    append_outbox(chat, reply)
    store_message(db, "marvin", chat, "out", text=reply)


async def main():
    if not OPENAI_API_KEY:
        log("OPENAI_API_KEY not set"); sys.exit(1)

    os.makedirs(AUDIO_DIR, exist_ok=True)
    db = get_db()
    log(f"agent starting — owner={OWNER_PHONE} self_chat={SELF_CHAT_JID}")
    log(f"connecting to mcp-marvin via stdio...")

    async with Client(MCP_CONFIG) as mcp_client:
        tools = await mcp_client.list_tools()
        openai_tools = [mcp_tool_to_openai(t) for t in tools]
        log(f"discovered {len(tools)} tools: {', '.join(t.name for t in tools[:8])}{'...' if len(tools) > 8 else ''}")

        offset = load_offset()
        log(f"watching {INBOX} from offset {offset}")

        while True:
            try:
                size = os.path.getsize(INBOX) if os.path.exists(INBOX) else 0
            except OSError:
                size = 0
            if size <= offset:
                await asyncio.sleep(0.5)
                continue

            with open(INBOX, "rb") as f:
                f.seek(offset)
                chunk = f.read()
            offset += len(chunk)

            for raw in chunk.decode("utf-8", errors="replace").splitlines():
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    log(f"!! bad jsonl: {raw[:80]}"); continue
                await process_message(mcp_client, openai_tools, db, msg)

            save_offset(offset)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        log("agent stopped")

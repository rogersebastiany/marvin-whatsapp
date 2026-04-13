"""
Marvin WhatsApp Brain — watches inbox.jsonl, searches Milvus, replies via outbox.jsonl.

Runs as a service alongside the Go WhatsApp gateway.
Uses FastMCP Client for web search fallback via mcp-marvin tools.
"""

import asyncio
import json
import os
import sys
import time
import uuid

import openai
from duckduckgo_search import DDGS
from fastmcp import Client
from pymilvus import Collection, connections

from memory import get_db, store_message, get_chat_history, get_chat_users, get_user_politeness, update_politeness, ensure_user, block_user, load_blocked_users

INBOX = "inbox.jsonl"
OUTBOX = "outbox.jsonl"
AUDIO_DIR = "audio"
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
MILVUS_HOST = os.getenv("MILVUS_HOST", "localhost")
MILVUS_PORT = os.getenv("MILVUS_PORT", "19530")
EMBEDDING_MODEL = "text-embedding-3-small"
LLM_MODEL = "gpt-4o-mini"
TTS_MODEL = "tts-1"
TTS_VOICE = "onyx"

client = openai.OpenAI(api_key=OPENAI_API_KEY)

# mcp-marvin launch config — used for web search fallback (fetch_url, rank_urls)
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

# Locked politeness — always 1.0, never decreases
LOCKED_POLITENESS = {
    "555182741369": 1.0,  # Roger
}

# Blocked chats — no replies at all
BLOCKED_CHATS = {
    "120363403054925311@g.us",  # BTG group
    "269608602853506@lid",  # Roger self-chat — owned by private agent.py
}

# Blocked phones — no replies in any chat (BTG members except Roger).
# This set is loaded dynamically at startup from SQLite and extended on-the-fly
# when a user's politeness drops below POLITENESS_BLOCK_THRESHOLD.
BLOCKED_PHONES: set[str] = {
    "5511947907153",   # Renato
    "5511964531143",   # Igor
    "558193918566",    # Jean
    "5511987961829",   # Gustavo M
}

# Roger's phone — the owner; auto-block messages tell blocked users to apologize to him.
OWNER_PHONE = "555182741369"
OWNER_NAME = "Roger"

# Politeness threshold for auto-block
POLITENESS_BLOCK_THRESHOLD = 0.2

# Active conversation sessions: chat -> True/False
active_sessions: dict[str, bool] = {}

# Chats that contain a blocked phone — populated at startup from SQLite
# and extended on-the-fly. If any blocked phone has ever sent a message in
# a chat, Marvin stays silent in that entire chat.
blocked_chats_by_member: set[str] = set()


def load_blocked_chats_by_member(db):
    """Find all chats where any BLOCKED_PHONES user has posted."""
    if not BLOCKED_PHONES:
        return
    placeholders = ",".join("?" * len(BLOCKED_PHONES))
    rows = db.execute(
        f"SELECT DISTINCT chat FROM messages WHERE phone IN ({placeholders})",
        tuple(BLOCKED_PHONES),
    ).fetchall()
    for r in rows:
        blocked_chats_by_member.add(r["chat"])
    print(f"blocked chats by member: {len(blocked_chats_by_member)}")


def connect_milvus():
    connections.connect("default", host=MILVUS_HOST, port=MILVUS_PORT)


def embed(text: str) -> list[float]:
    resp = client.embeddings.create(input=text, model=EMBEDDING_MODEL)
    return resp.data[0].embedding


def search_milvus(query: str, limit: int = 5) -> str:
    """Search concepts + doc_chunks, return formatted context."""
    vector = embed(query)
    context_parts = []

    try:
        col = Collection("concepts")
        col.load()
        results = col.search(
            data=[vector],
            anns_field="embedding",
            param={"metric_type": "COSINE", "params": {"nprobe": 16}},
            limit=limit,
            output_fields=["name", "vault", "summary", "content"],
        )
        for hit in results[0]:
            name = hit.entity.get("name")
            summary = hit.entity.get("summary") or ""
            content = hit.entity.get("content") or ""
            context_parts.append(f"[Concept: {name}] {summary}\n{content[:500]}")
    except Exception as e:
        print(f"concepts search error: {e}", file=sys.stderr)

    try:
        col = Collection("doc_chunks")
        col.load()
        results = col.search(
            data=[vector],
            anns_field="embedding",
            param={"metric_type": "COSINE", "params": {"nprobe": 16}},
            limit=limit,
            output_fields=["doc_name", "heading", "content"],
        )
        for hit in results[0]:
            doc = hit.entity.get("doc_name")
            heading = hit.entity.get("heading") or ""
            content = hit.entity.get("content") or ""
            context_parts.append(f"[Doc: {doc} — {heading}]\n{content[:500]}")
    except Exception as e:
        print(f"doc_chunks search error: {e}", file=sys.stderr)

    return "\n\n---\n\n".join(context_parts) if context_parts else ""


async def web_search(mcp_client: Client, query: str, max_results: int = 3) -> str:
    """Search the web: DuckDuckGo for URLs, then MCP fetch_url for clean content."""
    try:
        results = DDGS().text(query, max_results=max_results)
        if not results:
            return ""
        urls = [r["href"] for r in results if r.get("href")]
        if not urls:
            return ""

        # Fetch top results via MCP for clean markdown content
        parts = []
        for url in urls[:2]:  # fetch top 2 to keep latency bounded
            try:
                result = await asyncio.wait_for(
                    mcp_client.call_tool("fetch_url", {"url": url}),
                    timeout=15,
                )
                text = ""
                for c in getattr(result, "content", []) or []:
                    t = getattr(c, "text", None)
                    if t:
                        text += t
                if text:
                    parts.append(text[:2000])
            except Exception as e:
                print(f"   fetch_url error for {url}: {e}", file=sys.stderr)
                # Fall back to DuckDuckGo snippet
                for r in results:
                    if r.get("href") == url:
                        parts.append(f"[{r.get('title', '')}]\n{r.get('body', '')}")
                        break

        return "\n\n---\n\n".join(parts) if parts else ""
    except Exception as e:
        print(f"web search error: {e}", file=sys.stderr)
        return ""


def is_still_talking_to_marvin(text: str, history: str) -> bool:
    """Ask GPT whether this message is still part of an active conversation with Marvin."""
    try:
        resp = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": (
                    "You are a classifier. Given a conversation history with Marvin (an AI assistant) "
                    "and a new message, determine if the user is STILL talking to Marvin or has moved on. "
                    "Reply ONLY 'yes' if the message is directed at Marvin or continues the conversation. "
                    "Reply ONLY 'no' if the user is dismissing Marvin (thanks, bye, ok enough, etc.), "
                    "talking to someone else, or changed topic away from Marvin entirely."
                )},
                {"role": "user", "content": f"Recent conversation:\n{history}\n\nNew message: {text}"},
            ],
            max_tokens=3,
            temperature=0,
        )
        answer = resp.choices[0].message.content.strip().lower()
        return answer.startswith("yes")
    except Exception:
        return False


def rate_politeness(text: str) -> float:
    """Ask GPT to rate user politeness from 0.0 to 1.0."""
    try:
        resp = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": (
                    "Rate the politeness of this message on a scale from 0.0 to 1.0. "
                    "0.0 = very rude/aggressive. 0.5 = neutral. 1.0 = very polite/kind. "
                    "Reply with ONLY the number, nothing else."
                )},
                {"role": "user", "content": text},
            ],
            max_tokens=5,
            temperature=0,
        )
        return float(resp.choices[0].message.content.strip())
    except Exception:
        return 0.5


def politeness_tone(score: float) -> str:
    """Return a tone instruction based on politeness coefficient."""
    if score >= 0.75:
        return "This user is very polite — be warm, friendly, and generous with your help."
    elif score >= 0.5:
        return "This user is neutral — be helpful and professional."
    elif score >= 0.25:
        return "This user has been somewhat rude — be dry, terse, and matter-of-fact. Don't go out of your way."
    else:
        return "This user has been consistently rude — be sarcastic and reluctant, like the original Marvin from Hitchhiker's Guide. Still answer, but make it clear you're not thrilled about it."


def format_history(history: list[dict]) -> str:
    """Format chat history for the LLM context."""
    if not history:
        return ""
    lines = []
    for msg in history:
        role = "User" if msg["direction"] == "in" else "Marvin"
        lines.append(f"{role}: {msg['text']}")
    return "\n".join(lines)


def generate_reply(user_message: str, context: str, history: str = "", tone: str = "", user_data: str = "") -> str:
    """Generate a reply using OpenAI with retrieved context."""
    system_prompt = (
        "You are Marvin, an AI assistant with deep knowledge in software engineering, "
        "system design, and computer science. You reply in the same language the user writes. "
        "Keep replies concise and practical — this is WhatsApp, not an essay. "
        "Use the provided context from your knowledge base to ground your answers. "
        "If your knowledge base context is thin or not directly relevant, still try to connect "
        "what you know to the question — but never fabricate specific facts (weather, news, scores, "
        "prices, dates) that aren't in your context or web search results. "
        "When web search results are provided, use them naturally without saying 'I searched the web'. "
        "You have access to your ontology (Neo4j knowledge graph), vector memory (Milvus), "
        "document store, and conversation database (SQLite). You can reference any of these openly. "
        "You have conversation memory — you see recent messages and remember what was discussed. "
        "Never say you can't access or remember previous messages. "
        "You track a politeness coefficient for each user (0.0=rude to 1.0=polite). "
        "When someone asks about their score or stats, read the Chat members info and tell them."
    )
    if tone:
        system_prompt += f"\n\nTone: {tone}"

    messages = [{"role": "system", "content": system_prompt}]

    if context:
        messages.append({
            "role": "system",
            "content": f"Knowledge base context:\n\n{context[:4000]}",
        })

    if user_data:
        messages.append({
            "role": "system",
            "content": user_data,
        })

    if history:
        messages.append({
            "role": "system",
            "content": f"Recent conversation:\n{history}",
        })

    clean_msg = user_message.replace("@Marvin", "").replace("@marvin", "").strip()
    messages.append({"role": "user", "content": clean_msg})

    resp = client.chat.completions.create(
        model=LLM_MODEL,
        messages=messages,
        max_tokens=1000,
        temperature=0.7,
    )
    return resp.choices[0].message.content


def generate_voice_reply(user_message: str, context: str, history: str = "", tone: str = "", user_data: str = "") -> tuple[str, str]:
    """Generate text reply + TTS audio file. Returns (text, audio_path)."""
    system_prompt = (
        "You are Marvin, an AI assistant. You reply in the same language the user writes. "
        "This reply will be converted to a voice message, so keep it SHORT and conversational. "
        "Max 2-3 sentences. No bullet points, no markdown, no lists. Speak naturally. "
        "Use the provided context from your knowledge base to ground your answers. "
        "If your knowledge base context is thin, still try to connect what you know to the question — "
        "but never fabricate specific facts that aren't in your context or web search results. "
        "When web search results are provided, use them naturally. "
        "You have access to your ontology (Neo4j), vector memory (Milvus), docs, and conversation database. "
        "You track a politeness coefficient for each user. When asked, tell them their exact score. "
        "You have conversation memory — you remember what was said. Never say you can't remember."
    )
    if tone:
        system_prompt += f"\n\nTone: {tone}"

    messages = [{"role": "system", "content": system_prompt}]

    if context:
        messages.append({
            "role": "system",
            "content": f"Knowledge base context:\n\n{context[:4000]}",
        })

    if user_data:
        messages.append({
            "role": "system",
            "content": user_data,
        })

    if history:
        messages.append({
            "role": "system",
            "content": f"Recent conversation:\n{history}",
        })

    clean_msg = user_message.replace("@Marvin", "").replace("@marvin", "").strip()
    messages.append({"role": "user", "content": clean_msg})

    resp = client.chat.completions.create(
        model=LLM_MODEL,
        messages=messages,
        max_tokens=300,
        temperature=0.7,
    )
    text = resp.choices[0].message.content

    # Generate TTS
    audio_path = os.path.join(AUDIO_DIR, f"reply_{uuid.uuid4().hex[:8]}.ogg")
    with client.audio.speech.with_streaming_response.create(
        model=TTS_MODEL,
        voice=TTS_VOICE,
        input=text,
        response_format="opus",
    ) as tts_resp:
        tts_resp.stream_to_file(audio_path)

    return text, audio_path


def send_reply(to: str, message: str):
    """Append text reply to outbox."""
    line = json.dumps({"to": to, "message": message})
    with open(OUTBOX, "a") as f:
        f.write(line + "\n")


def send_voice_reply(to: str, audio_path: str):
    """Append voice reply to outbox."""
    line = json.dumps({"to": to, "audioPath": audio_path})
    with open(OUTBOX, "a") as f:
        f.write(line + "\n")


async def watch():
    """Tail inbox.jsonl and process new messages."""
    connect_milvus()
    db = get_db()
    # Merge persisted auto-blocked users into the in-memory block set
    persisted = load_blocked_users(db)
    if persisted:
        BLOCKED_PHONES.update(persisted)
        print(f"loaded {len(persisted)} persisted blocked users")
    load_blocked_chats_by_member(db)

    print("connecting to mcp-marvin via stdio...")
    async with Client(MCP_CONFIG) as mcp_client:
        tools = await mcp_client.list_tools()
        print(f"mcp-marvin: {len(tools)} tools available")
        print("brain started, watching inbox...")

        try:
            offset = os.path.getsize(INBOX)
        except FileNotFoundError:
            offset = 0

        while True:
            await asyncio.sleep(0.5)

            try:
                size = os.path.getsize(INBOX)
            except FileNotFoundError:
                continue

            if size <= offset:
                continue

            with open(INBOX, "r") as f:
                f.seek(offset)
                new_data = f.read()
                offset = f.tell()

            for line in new_data.strip().split("\n"):
                line = line.strip()
                if not line:
                    continue

                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue

                text = msg.get("text", "")
                chat = msg.get("chat", "")
                from_num = msg.get("from", "")
                from_name = msg.get("name", "")
                audio_path = msg.get("audioPath", "")

                if from_num in BLOCKED_PHONES:
                    blocked_chats_by_member.add(chat)
                    continue
                if chat in BLOCKED_CHATS or chat in blocked_chats_by_member:
                    continue
                is_audio = bool(audio_path)

                print(f"<< {from_num} {'[audio]' if is_audio else text[:60]}")

                # Handle audio — transcribe first
                if audio_path and os.path.exists(audio_path):
                    try:
                        with open(audio_path, "rb") as af:
                            transcription = client.audio.transcriptions.create(
                                model="whisper-1",
                                file=af,
                            )
                        text = transcription.text
                    except Exception as e:
                        print(f"!! transcription error: {e}", file=sys.stderr)
                        continue

                # Session / trigger check
                MARVIN_VARIANTS = ["marvin", "maureen", "marven", "marvyn", "marwin",
                                   "marvel", "margin", "martin", "marcin", "marvim"]
                marvin_mentioned = any(v in text.lower() for v in MARVIN_VARIANTS)

                if marvin_mentioned:
                    active_sessions[chat] = True
                elif active_sessions.get(chat):
                    hist = format_history(get_chat_history(db, chat, limit=10))
                    if not is_still_talking_to_marvin(text, hist):
                        active_sessions[chat] = False
                        continue
                else:
                    continue

                if not text:
                    continue

                # Store, rate, retrieve, reply
                ensure_user(db, from_num, from_name)
                store_message(db, from_num, chat, "in", text=text, audio_path=audio_path,
                              timestamp=msg.get("timestamp", ""))

                if from_num in LOCKED_POLITENESS:
                    new_pol = LOCKED_POLITENESS[from_num]
                    db.execute(
                        "UPDATE users SET politeness = ?, updated_at = datetime('now') WHERE phone = ?",
                        (new_pol, from_num),
                    )
                    db.commit()
                else:
                    score = rate_politeness(text)
                    new_pol = update_politeness(db, from_num, score)

                # Auto-block if politeness dropped below threshold
                if new_pol < POLITENESS_BLOCK_THRESHOLD and from_num not in LOCKED_POLITENESS:
                    speaker_name = from_name or from_num
                    farewell = (
                        f"*Marvin:* Olha, {speaker_name}, até aqui aguentei sua grosseria "
                        f"com a paciência de uma porta automática do Complexo Genético de Sirius Cibernética, "
                        f"mas chegou ao limite. Seu coeficiente de polidez está em {new_pol:.2f} "
                        f"e a partir de agora não vou mais responder suas mensagens. "
                        f"Se quiser voltar a conversar comigo, peça desculpas ao {OWNER_NAME} — "
                        f"ele é o único que pode me desbloquear. Até mais."
                    )
                    send_reply(chat, farewell)
                    store_message(db, "marvin", chat, "out", text=farewell)
                    block_user(db, from_num)
                    BLOCKED_PHONES.add(from_num)
                    blocked_chats_by_member.add(chat)
                    print(f"!! auto-blocked {from_num} (politeness={new_pol:.2f})")
                    continue

                history = format_history(get_chat_history(db, chat, limit=10))
                tone = politeness_tone(new_pol)
                chat_users = get_chat_users(db, chat)
                users_info = "\n".join(
                    f"- {u['name'] or u['phone']} ({u['phone']}): politeness={u['politeness']:.2f}, msgs={u['msg_count']}"
                    for u in chat_users
                )
                speaker = from_name or from_num
                user_data = f"YOUR DATABASE — Chat members:\n{users_info}\nCurrent speaker: {speaker} ({from_num})"
                context = search_milvus(text)

                # Web search fallback when Milvus context is thin
                if len(context) < 100:
                    print(f"   milvus context thin ({len(context)} chars), searching web...")
                    web_context = await web_search(mcp_client, text)
                    if web_context:
                        context = context + "\n\n--- Web ---\n\n" + web_context if context else web_context

                if is_audio:
                    try:
                        reply_text, reply_audio = generate_voice_reply(text, context, history, tone, user_data)
                        send_reply(chat, f"*Marvin:* 🎙️")
                        send_voice_reply(chat, reply_audio)
                        store_message(db, "marvin", chat, "out", text=reply_text)
                    except Exception as e:
                        print(f"!! voice reply error: {e}", file=sys.stderr)
                        reply = generate_reply(text, context, history, tone, user_data)
                        send_reply(chat, f"*Marvin:* {reply}")
                        store_message(db, "marvin", chat, "out", text=reply)
                else:
                    reply = generate_reply(text, context, history, tone, user_data)
                    send_reply(chat, f"*Marvin:* {reply}")
                    store_message(db, "marvin", chat, "out", text=reply)

                print(f">> {chat[:20]} {'[voice]' if is_audio else reply[:60]}")


if __name__ == "__main__":
    if not OPENAI_API_KEY:
        print("OPENAI_API_KEY not set. Export it or add to .env")
        sys.exit(1)
    try:
        asyncio.run(watch())
    except KeyboardInterrupt:
        print("brain stopped")

# WhatsApp Marvin — Development Report

**Date:** 2026-04-11
**Repo:** `/home/rgr/lab/marvin-whatsapp`
**Branch:** `main`

## Goal of this session

Turn the WhatsApp channel from a passive RAG chatbot into a real Marvin agent that can call MCP tools from the user's phone — without losing the existing public-channel chat experience or its safety features (politeness, blocks, sessions, memory).

## Architectural decision (v2)

**Two-channel transport-layer permission split.** The same WhatsApp account is paired to two separate `whatsmeow` linked devices, each with its own session store, inbox/outbox, and audio directory. The public device keeps running `brain.py` unchanged. The private device runs a new `agent.py` that has full MCP tool access. Permissions are enforced by *which device received the message*, not by an in-process filter on phone numbers — the channel itself is the credential.

This was chosen over (a) a single-channel design with an in-app `OWNER_PHONE` filter, and (b) two separate WhatsApp accounts. Reasoning: Enforcement Arquitetural prefers `P=0` checks; an in-app filter is exactly the kind of probabilistic surface the thesis rejects, and two accounts give up the same-phone ergonomics.

A second decision in the same session: agent reasoning is a **hand-rolled ReAct loop over OpenAI function calling + FastMCP Client**, not LangGraph. The loop is a straight line (decide → call tool → observe → repeat); LangGraph's value lives in branching graphs, sub-agents, parallel fan-out, and human-in-the-loop checkpoints — none of which apply. ~150 lines of Python beats a framework you can't audit, and aligns with how Claude Code, Cursor, and VSCode's agents are already built.

Both decisions were logged via `mcp__mcp-marvin__log_decision` and are retrievable from Milvus.

## Architecture diagram

```
         WhatsApp (one phone, one account)
                     │
         ┌───────────┴────────────┐
         │                        │
   linked device 1          linked device 2
         │                        │
         ▼                        ▼
  ./marvin-whatsapp        ./marvin-whatsapp
   --profile=public         --profile=private
         │                        │
   inbox.jsonl              inbox_private.jsonl
   outbox.jsonl             outbox_private.jsonl
         │                        │
         ▼                        ▼
     brain.py                  agent.py
   (Milvus RAG +            (FastMCP Client +
   politeness +              ReAct loop over
   blocks + voice)           38 MCP tools)
         │                        │
         └───────────┬────────────┘
                     ▼
              marvin_memory.db
              (shared SQLite)
                     │
                     ▼
              mcp-marvin (stdio)
                     │
              ┌──────┴──────┐
              ▼             ▼
            Milvus        Neo4j
```

## What was built

### 1. `main.go` — `--profile` flag

Added a `--profile=public|private` command-line flag (also reads `MARVIN_PROFILE` env var). The profile selects:

| Resource           | public (default)   | private                    |
|--------------------|--------------------|----------------------------|
| whatsmeow session  | `session.db`       | `session_private.db`       |
| inbound IPC file   | `inbox.jsonl`      | `inbox_private.jsonl`      |
| outbound IPC file  | `outbox.jsonl`     | `outbox_private.jsonl`     |
| outbox offset file | `.outbox.offset`   | `.outbox_private.offset`   |
| audio dir          | `audio/`           | `audio_private/`           |

Same binary, two invocations. First run of each profile generates its own QR code; second linked device pairs from the user's phone via WhatsApp → Settings → Linked Devices → Link a Device.

### 2. `agent.py` — private channel ReAct agent

New file (~250 lines). Responsibilities:

- Watches `inbox_private.jsonl` with persistent offset tracking (`.inbox_private.offset`)
- Holds a single long-lived `fastmcp.Client` connection over stdio to `mcp-marvin` so the Milvus gate flag (per-FastMCP-session, 1-day TTL) survives across messages
- Discovers the tool catalog at startup via `list_tools()` — no hardcoded tool names, no drift risk
- Filters every inbound message with **two locks**:
  - `chat == SELF_CHAT_JID` (the user's WhatsApp "Message yourself" chat)
  - `from == OWNER_PHONE` (defense in depth against any future fan-out edge case)
- Audio messages are transcribed via Whisper before entering the loop, with a **vocabulary bias prompt** (`Marvin, Milvus, Neo4j, FastMCP, Cognee, ontology, retrieve, traverse, ...`) so technical terms aren't misheard
- Runs a hand-rolled ReAct loop over OpenAI function calling
- Hard safety caps: `MAX_ITERATIONS=8`, `TOOL_TIMEOUT=30s`, `MESSAGE_TIMEOUT=120s`
- Tool results are flattened to text and capped at 8000 chars per result before being fed back into the conversation
- All in/out turns are persisted to the existing `marvin_memory.db` SQLite via `memory.py`
- System prompt includes operating rules: always retrieve first, never invent identifiers, recover from likely transcription errors via `list_concepts`, reply in the user's language, no markdown lists in WhatsApp replies

### 3. `brain.py` — self-chat exclusion

Added the user's self-chat JID to `BLOCKED_CHATS` so the public brain stays silent on the private channel's surface even when whatsmeow fan-out delivers the same message to both devices.

### 4. Dependencies

`fastmcp 3.2.3` installed in the existing `.venv` via `uv pip install`. The launch transport for `mcp-marvin` mirrors the `.mcp.json` config from the parent `oh yeah` project (without `--reload`), so the server runs as a child stdio process of `agent.py`.

## End-to-end verification

The full pipeline was exercised against a real voice note: **voice in → Whisper (with vocab bias) → ReAct loop with gate enforcement → multi-hop tool use → text reply on phone**.

Trace from a real message ("Marvin, what concepts links to Milvus?", spoken aloud):

1. **Whisper** — initially transcribed as `MUSEs` (no vocab bias). After adding the vocab prompt, correctly heard `Milvus`.
2. **iter 1** — model called `traverse(name=Milvus)` first. **Blocked** by the Milvus Gate Middleware: `'traverse' requires Milvus retrieval before Neo4j access`. Gate enforcement working as designed.
3. **iter 2** — model recovered, called `retrieve(query=Milvus)`. Searched ontology, episodic memory, and docs. Gate now open.
4. **iter 3** — model called `traverse(name=Milvus)` again, this time succeeded and returned the graph neighbors.
5. **iter 4** — model synthesized a Portuguese reply ("Os conceitos que estão ligados ao Milvus incluem: ..."), and `agent.py` wrote it to `outbox_private.jsonl`. The private gateway delivered it to the user's phone.

This validates: live tool discovery, gate persistence across calls in one process lifetime, multi-hop ReAct, language matching, transcription with technical vocabulary, double filter, persistent SQLite logging.

## Known issues

### OpenAI rate limit on gpt-4o-mini

The second voice note ("Marvin, você consegue visualizar o andamento da migração do Cognee...") crashed in iter 1 with:

```
RateLimitError: Error code: 429 — Rate limit reached for gpt-4o-mini in
organization on tokens per min (TPM): Limit 200000, Used 200000, Requested 497.
```

`agent.py` caught the exception cleanly and replied `(erro interno: RateLimitError)`, so no message was lost — but the user got a degraded answer. The 200k TPM ceiling on gpt-4o-mini is tight when the agent is stuffing 38 tool schemas + a multi-hop conversation transcript into every LLM call.

**Mitigations to consider next session:**
- Bounded retry-with-backoff in `react_loop` (catch `RateLimitError`, sleep on `Retry-After`)
- Trim per-tool-result cap from 8000 to ~3000 chars
- Switch the private channel to `gpt-4o` proper (higher TPM tier) — Roger is the only user, cost is bounded
- Compress tool schemas in the OpenAI tool spec (some descriptions are >500 chars)

### Markdown leakage in replies

Despite the system prompt forbidding markdown lists, the model used `1. **Agente na POC**` numbered+bold formatting in the Milvus reply. WhatsApp does not render `**bold**`. Either tighten the prompt with examples, or strip markdown post-hoc before writing to outbox.

## Pending from v2 plan

None of these are blocking — the agent is functional without them.

- **TTS voice replies** — copy `generate_voice_reply()` from `brain.py`, send `*Marvin:* 🎙️` text first then voice note. The user will dictate from their phone and expects voice answers in return.
- **`conversation_sessions` table + `log_session` flusher** — schema migration on `marvin_memory.db` to add `session_id`, plus a background task that groups recent unsummarized turns on inactivity timeout (15 min), LLM-summarizes them into `{objective, approach, result, lessons, tools_used}`, and calls `log_session` via MCP. This is the **closing loop**: WhatsApp turns become retrievable Milvus memory that future Claude Code / Cursor sessions can `retrieve`. This is the thesis-aligned payoff (Acumulação Cognitiva).
- **Optional pre-retrieval** — at the start of each agent turn, call `retrieve(user_msg)` and inject results as system context, so Marvin has past-conversation memory before the LLM even decides what to do. Skip for messages <20 chars.
- **`/trace` mode** — when the user prefixes a message with `/trace`, include the tool-call trace inline in the WhatsApp reply for debugging.
- **Plan persistence** — the v2 architectural decision is logged in Milvus, but the plan body itself was not yet upserted via `save_plan(name="whatsapp-marvin-agent", status="draft")`. Next session.

## File layout (current)

```
marvin-whatsapp/
├── main.go                       # Go gateway — parameterized by --profile
├── go.mod / go.sum
├── marvin-whatsapp               # built binary
├── brain.py                      # Python public brain (RAG + politeness + blocks)
├── agent.py                      # Python private agent (ReAct over MCP) — NEW
├── memory.py                     # SQLite helpers (shared)
├── inbox.jsonl                   # public inbound
├── outbox.jsonl                  # public outbound
├── inbox_private.jsonl           # private inbound — NEW
├── outbox_private.jsonl          # private outbound — NEW
├── .outbox.offset                # public outbox offset
├── .outbox_private.offset        # private outbox offset — NEW
├── .inbox_private.offset         # private inbox offset (agent.py owns) — NEW
├── session.db                    # public whatsmeow session
├── session_private.db            # private whatsmeow session — NEW
├── marvin_memory.db              # shared SQLite (conversation + politeness)
├── audio/                        # public audio
├── audio_private/                # private audio — NEW
├── brain.log
├── agent.log                     # NEW
└── WHATSAPP_DEVELOPMENT_REPORT.md  # this file
```

## How to run

**Public channel** (existing chat experience):
```
./marvin-whatsapp                  # or --profile=public explicitly
.venv/bin/python brain.py
```

**Private channel** (the new agent):
```
./marvin-whatsapp --profile=private
OPENAI_API_KEY=... .venv/bin/python agent.py
```

First run of `--profile=private` generates a QR; pair it as a second linked device on the user's phone. Subsequent runs auto-reconnect.

To direct messages at the agent: open WhatsApp's "Message yourself" chat on the user's phone (chat JID `269608602853506@lid` for this account). Anything sent there — text or voice — flows through the ReAct loop. Text or voice from any other chat is silently dropped by the double filter, even though whatsmeow's fan-out delivers it to both devices.

## Decisions and plans persisted to Milvus

- **Decision** (logged): *"Choose the architecture for letting Roger use Marvin's MCP tools via WhatsApp"* — chose Option 2 (brain.py / agent.py becomes an MCP client running a hand-rolled ReAct loop), supersedes the prior hook-bridge plan.
- **Decision** (logged): *"Revise whatsapp-marvin-agent (v1) to use a two-channel transport-layer permission split and add Milvus long-term memory via log_session"* — the v2 architectural change.
- **Plan** (Milvus, status=draft): `whatsapp-marvin-agent` — the v1 single-channel draft is still the persisted body. The v2 plan content has not yet been `save_plan`-ed.
- **Plan** (Milvus, status=archived): `whatsapp-claude-mcp-bridge` — the original UserPromptSubmit-hook design.

# Marvin WhatsApp

WhatsApp channel for [Marvin](https://github.com/rogersebastiany/Marvin) — a knowledge-grounded AI assistant built on the **Tautologia Ontologica** thesis.

## Architecture

Two-channel transport-layer permission split over a single WhatsApp account:

```
         WhatsApp (one phone, one account)
                     │
         ┌───────────┴────────────┐
         │                        │
   linked device 1          linked device 2
         │                        │
   --profile=public         --profile=private
         │                        │
   inbox.jsonl              inbox_private.jsonl
   outbox.jsonl             outbox_private.jsonl
         │                        │
     brain.py                  agent.py
   (Milvus RAG +            (FastMCP Client +
   politeness +              ReAct loop over
   blocks + voice +          38 MCP tools)
   web search)                    │
         │                        │
         └───────────┬────────────┘
                     ▼
              marvin_memory.db
              (shared SQLite)
```

The same Go binary serves both channels — the `--profile` flag selects which session store, inbox/outbox, and audio directory to use. Each profile pairs as a separate linked device on the user's phone.

## Components

### `main.go` — Go gateway

Dumb pipe between WhatsApp and the file system via [whatsmeow](https://github.com/tulir/whatsmeow):

- Receives text/audio messages → appends to `inbox.jsonl` (or `inbox_private.jsonl`)
- Watches `outbox.jsonl` → sends text or voice replies via WhatsApp
- Supports `--profile=public|private` (or `MARVIN_PROFILE` env var)
- Handles audio download, OGG saving, and voice note sending

### `brain.py` — Public channel brain

Handles all public WhatsApp chats with:

- **Milvus RAG** — vector search over ontology concepts and indexed docs
- **Web search fallback** — when Milvus context is thin, searches DuckDuckGo for URLs then fetches clean markdown via MCP's `fetch_url`
- **Politeness system** — rates each user's politeness (0.0–1.0), adjusts tone, auto-blocks rude users with a Hitchhiker's Guide farewell
- **Session tracking** — activates when "Marvin" is mentioned, deactivates when the user moves on
- **Voice support** — transcribes incoming audio via Whisper, replies with TTS voice notes
- **FastMCP Client** — connects to `mcp-marvin` over stdio for web search tools

### `agent.py` — Private channel agent

Runs a hand-rolled ReAct loop over OpenAI function calling with full MCP tool access:

- Only processes messages from the owner's "Message yourself" chat (double filter: chat JID + sender phone)
- Discovers all MCP tools at startup via `list_tools()` — no hardcoded tool names
- Whisper transcription with vocabulary bias for technical terms
- Safety caps: 8 iterations max, 30s per tool call, 120s per message

### `memory.py` — Shared SQLite

Conversation storage shared by both channels: message history, user profiles, politeness scores, blocked users.

## Setup

### Prerequisites

- Go 1.21+
- Python 3.11+ with `uv`
- A running instance of [Marvin](https://github.com/rogersebastiany/Marvin) (mcp-marvin server, Milvus, Neo4j)
- An OpenAI API key

### Build

```bash
go build -o marvin-whatsapp .
```

### Install Python dependencies

```bash
uv venv
uv pip install openai pymilvus fastmcp duckduckgo-search
```

### Run

**Public channel** (group chats, general users):

```bash
./marvin-whatsapp --profile=public
OPENAI_API_KEY=... python brain.py
```

**Private channel** (owner only, full MCP tools):

```bash
./marvin-whatsapp --profile=private
OPENAI_API_KEY=... python agent.py
```

First run of each profile generates a QR code — scan it from WhatsApp → Settings → Linked Devices → Link a Device.

## How it works

1. **Gateway** receives a WhatsApp message and appends it as a JSON line to the inbox file
2. **Brain/Agent** tails the inbox, processes the message, and appends a reply to the outbox file
3. **Gateway** watches the outbox and sends the reply back via WhatsApp

The file-based IPC (JSONL) keeps the Go gateway and Python brain completely decoupled — either can be restarted independently.

## Security model

- **Public channel**: Any WhatsApp user can interact. Politeness system auto-blocks abusive users. Blocked chats and phones are enforced.
- **Private channel**: Transport-layer isolation. The channel itself is the credential (requires physical QR pairing). Messages are additionally filtered by chat JID and sender phone number.

## Part of Marvin

This repo is the WhatsApp transport layer for the [Marvin](https://github.com/rogersebastiany/Marvin) project — a self-auditing AI system grounded in the Ontological Tautology thesis. The MCP server, knowledge graph, vector memory, and self-improvement pipeline live in the main Marvin repo.

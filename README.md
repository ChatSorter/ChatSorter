# ChatSorter

ChatSorter is a memory engine for chatbots. It turns a running conversation into three layers of memory, stores them as plain JSON on disk, and returns the most relevant pieces when the bot needs context, so you don't have to resend the whole chat history on every turn.

It runs on your own machine with [Ollama](https://ollama.com). No cloud account is required.

## How it works

| Layer | What it holds |
|---|---|
| 1. Rolling buffer | The latest messages, grouped in windows of 5. |
| 2. Summaries | One narrative summary per window, written by a local model. |
| 3. Facts | Structured facts per person (name, job, pets, plans), each with a confidence, a session date, and a validity range. A newer fact can supersede an older one. |

At retrieval time, the query is embedded and scored against stored summaries and facts. Results carry labels such as an upcoming event, an event whose date has passed, or a status that has not been mentioned for 60 days.

Memory is scoped by company, user and chat. Facts from one chat are not visible in another unless cross-chat is switched on.

## Requirements

- Python 3.10 or newer (developed and tested on 3.13; other versions are untested)
- [Ollama](https://ollama.com) running on `localhost:11434`, with these models pulled:
  - `nomic-embed-text` for embeddings
  - `hf.co/unsloth/gemma-3-12b-it-GGUF:UD-Q3_K_XL` for summaries and fact extraction
- A GPU is strongly recommended for the 12B model.

The Ollama address and model names are currently constants in `chatsorter/features/embeddings/simple.py` and `chatsorter/features/summarization/generator.py`.

## Quick start

```
pip install chatsorter
ollama pull nomic-embed-text
ollama pull hf.co/unsloth/gemma-3-12b-it-GGUF:UD-Q3_K_XL
```

```python
from chatsorter import ChatSorter

sorter = ChatSorter(user_id="alice")

result = sorter.process("my name is alice and i live in seattle", chat_id="demo")
print(result["facts"])

print(sorter.search("where does alice live", chat_id="demo"))
```

Data is written under `./data` in the directory you run from, unless you set `BASE_DIR`.

The package on PyPI is built from the source in this repository. To work from source instead, clone the repository and run `pip install -e .` in its root.

## The SDK

| Method | What it does |
|---|---|
| `process(message, chat_id, retrieve_memories=True)` | Scores the message, extracts facts, buffers it, writes a summary every 5 messages, and optionally returns relevant memories. |
| `search(query, chat_id, max_results=5)` | Returns the best-matching summaries and facts. |
| `get_facts(chat_id)` | Returns the facts stored for that chat. |

## Project layout

| Path | Purpose |
|---|---|
| `chatsorter/sdk.py` | The entry point: the `ChatSorter` class, importable as `from chatsorter import ChatSorter`. |
| `chatsorter/features/memory/` | `processor.py` handles each incoming message; `retrieval.py` answers searches. |
| `chatsorter/features/summarization/` | Prompts and calls to the local model for summaries, facts and supersession checks. |
| `chatsorter/features/storage/` | JSON storage for summaries and facts, and the FAISS vector index. |
| `chatsorter/features/embeddings/` | Embeddings through Ollama, with a cache. |
| `chatsorter/features/scoring/`, `chatsorter/features/extraction/` | Importance and confidence scoring, and entity extraction. |
| `chatsorter/utils/`, `chatsorter/config.py` | Helpers and settings. |
| `benchmarks/` | The LoCoMo benchmark harness, method and results. |

## Configuration

Set these as ordinary environment variables.

| Variable | Default | Purpose |
|---|---|---|
| `BASE_DIR` | `./data` (current directory) | Where chats and vector indexes are stored |
| `ENVIRONMENT` | development | `production` or `staging` turns debug off |
| `PORT`, `DEBUG`, `LOG_LEVEL` | see `config.py` | Runtime settings |
| `CS_SEED` | `42` | Seed passed to the model |
| `CS_SUPERSESSION` | `1` | Set to `0` to switch off supersession checks |
| `CS_MAX_EMBED`, `CS_EMBED_WORKERS` | `1500`, `4` | Embedding limits at retrieval time |
| `CS_LEGACY_MASTER_FALLBACK` | `0` | Set to `1` to read `master.json` when a chat has no facts file yet |

## Known limitations

- `ChatSorter.clear_chat()` does not work yet; there is no per-chat delete in the storage layer.
- The `data_dir` argument of `ChatSorter` is accepted but ignored. Use `BASE_DIR`.
- There is no automated test suite in this repository yet.

## Status

This is early software. On the LoCoMo long-term memory benchmark (1,540 questions, one run, our own harness) it scored 70.6% with `gpt-6-sol` as a strict judge and 90.8% with `gpt-6-luna` judging under Mem0's prompt, on answers written by `gpt-6-luna`, with 200 retrieved memories. The two judging setups differ by about 20 points on the same answers, mostly because of the prompt, so read both. Method, caveats and the harness are in [`benchmarks/`](benchmarks/README.md). The harness calls a ChatSorter server that is not in this repository, so the full run cannot be repeated from the repository alone.

The engine stores data as unencrypted JSON files and has no authentication layer. If you expose it over a network, put your own access control in front of it.

## Hosted version

[chatsorter.com](https://chatsorter.com) offers a managed API built on this engine, with authentication, billing and operations around it. You do not need it to use this repository.

## How this was built

ChatSorter was built with AI coding assistants. Jacob, the author, directed the work and rigorously evaluated the results.

## License and contributing

Released under the GNU Affero General Public License v3.0 (see `LICENSE`). If you run a modified version as a network service, the AGPL requires you to offer its source to your users. If the AGPL does not suit you, contact jacob@chatsorter.com about other licensing.

Outside contributions need a signed contributor agreement first; see `CLA.md`. The ChatSorter name and logo are covered separately in `TRADEMARK.md`. Security reports go to the address in `SECURITY.md`.

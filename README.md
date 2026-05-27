# Public Agent

End-to-end TUI agent with:
- LM Studio chat + embeddings (OpenAI-compatible API)
- RAG on Qdrant
- S3/MinIO document ingestion and conversation export
- DuckDB conversation history + long-term memory
- Arize Phoenix tracing

## Quick Start
Windows (PowerShell):

```powershell
Copy-Item .env.example .env
python -m pip install -r requirements.txt
docker compose up -d
python startup_check.py
python .\tui_agent.py
```

macOS/Linux (bash/zsh):

```bash
cp .env.example .env
python3 -m pip install -r requirements.txt
docker compose up -d
python3 startup_check.py
python3 ./tui_agent.py
```

## Project Files
- `tui_agent.py`: main interactive agent
- `startup_check.py`: readiness checks and bucket bootstrap
- `.env.example`: environment template
- `requirements.txt`: Python dependencies
- `docker-compose.yml`: local service definitions (optional, not auto-started)

## 1. Prerequisites
You need these services running before launching the agent:
- LM Studio (application open)
- LM Studio development server running (OpenAI-compatible local server enabled)
- Qdrant
- MinIO (or S3-compatible endpoint)
- Arize Phoenix (optional but recommended)

This repository does not auto-run Docker from scripts, so you must start containers manually when needed.

## LM Studio Models and VRAM (4096 Context Window)
This setup uses LM Studio for both chat and embeddings.

Chat model selection is now controlled by `.env` via `OPENAI_MODEL`.

Chat models used during testing:
- `liquid/lfm2.5-1.2b`
- `nvidia/nemotron-3-nano-4b`
- `qwen/qwen3.5-9b`

Embedding model used:
- `text-embedding-nomic-embed-text-v1.5`

You can use different models if they are available in your LM Studio instance and exposed by the local development server.

The table below shows practical VRAM estimates for a 4096-token context window in LM Studio.

| Model | Type | Typical Quantization | Minimum VRAM (runs) | Recommended VRAM (stable) | Notes |
|---|---|---|---:|---:|---|
| liquid/lfm2.5-1.2b | Chat | Q4_K_M | 2 GB | 4 GB | Very lightweight option; good for low-end GPUs. |
| nvidia/nemotron-3-nano-4b | Chat | Q4_K_M | 5 GB | 8 GB | Good balance between quality and speed. |
| qwen/qwen3.5-9b | Chat | Q4_K_M | 10 GB | 14 GB | Better quality; significantly higher VRAM demand. |
| text-embedding-nomic-embed-text-v1.5 | Embedding | FP16 / Q8 | 1 GB | 2 GB | Used for vectorization during ingestion and retrieval. |

Sizing notes:
- Values are estimates and can change with backend, quantization format, batch size, and GPU vendor.
- If VRAM is tight, reduce generation length (`CHAT_MAX_TOKENS`) and keep only one heavy model loaded at a time.
- For best responsiveness, keep one chat model plus one embedding model loaded in LM Studio.

## 2. Environment Setup
Create your local env file:

Windows (PowerShell):

```powershell
Copy-Item .env.example .env
```

macOS/Linux (bash/zsh):

```bash
cp .env.example .env
```

Then update values in `.env`.

Minimum required variables:
- `OPENAI_API_KEY` (for LM Studio, `lm-studio` is valid)
- `OPENAI_MODEL` (chat model name exposed by LM Studio)
- `LM_STUDIO_HOST`
- `LM_STUDIO_EMBEDDING_MODEL`
- `QDRANT_HOST`
- `QDRANT_COLLECTION`
- `S3_ENDPOINT`
- `S3_ACCESS_KEY`
- `S3_SECRET_KEY`
- `S3_BUCKET`
- `S3_CONVERSATION_BUCKET`
- `S3_ADDRESSING_STYLE`

Recommended values:
- `OPENAI_MODEL=liquid/lfm2.5-1.2b`
- `LM_STUDIO_HOST=http://localhost:1234/v1`
- `S3_ADDRESSING_STYLE=path`
- `MODEL_CONTEXT_WINDOW=4096`
- `CHAT_MAX_TOKENS=1024`

## 3. Install Dependencies
Windows (PowerShell):

```powershell
python -m pip install -r requirements.txt
```

macOS/Linux (bash/zsh):

```bash
python3 -m pip install -r requirements.txt
```

## 4. Start Docker Services (if not already running)
Start the services from `docker-compose.yml` in this folder.

Windows (PowerShell):

```powershell
docker compose up -d
```

macOS/Linux (bash/zsh):

```bash
docker compose up -d
```

## 5. Check Services and Bootstrap Buckets
Run startup checks after your services are up:

Windows (PowerShell):

```powershell
python startup_check.py
```

macOS/Linux (bash/zsh):

```bash
python3 startup_check.py
```

What this script does:
- Validates LM Studio reachability
- Validates Qdrant reachability
- Validates Phoenix reachability
- Validates S3/MinIO connectivity
- Creates `S3_BUCKET` and `S3_CONVERSATION_BUCKET` if missing

## 6. Launch the Agent
Windows (PowerShell):

```powershell
python .\tui_agent.py
```

macOS/Linux (bash/zsh):

```bash
python3 ./tui_agent.py
```

At startup you should see:
- Help panel
- Conversation ID
- Prompt waiting for input

## 7. Usage
### 7.1 Enter the agent
Start the app and confirm the interactive prompt appears.

![Entering the agent](images/entry_point.png)

### 7.2 Process a file from S3/MinIO
Use `/ingest` to process markdown files from your configured S3 prefix.

```text
/ingest <YOUR_S3_PATH>
```

![Processing file from S3](images/processing_file_from_s3.png)

### 7.3 Help and exit commands
Use `/help` to show all commands and `exit` or `/exit` to close the app.

```text
/help
exit
```

![Help and exit](images/help_and_exit.png)

## 8. Manual End-to-End Flow
Inside the TUI, run the following sequence:

1. `/help`
2. `/ingest your-prefix/`
3. Ask a normal question (non-command text)
4. `/remember project | some long-term note`
5. `/memsearch project`
6. `/sql SELECT count(*) AS total_messages FROM messages`
7. `/history`
8. `/export`
9. `exit` or `/exit`

## 9. Commands Reference
- `/help`
- `/new [title]`
- `/export`
- `/ingest <s3_prefix>`
- `/upload <local_file.md> <s3_key>`
- `/download <s3_key> <local_file.md>`
- `/sql <SELECT ...>`
- `/remember <key> | <value>`
- `/memsearch <text>`
- `/history`
- `exit` / `/exit`

## 10. Troubleshooting
- LM Studio not reachable:
   Verify `LM_STUDIO_HOST`, confirm model(s) are loaded, and make sure the LM Studio development server is running.

- Qdrant errors:
   Verify `QDRANT_HOST` and port accessibility.

- S3/MinIO errors:
   Verify endpoint/credentials and keep `S3_ADDRESSING_STYLE=path` for local setups.

- DuckDB locked file:
   Set a different `DUCKDB_PATH` when another process is using the same DB file.

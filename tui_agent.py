import asyncio
import json
import os
import uuid
from datetime import datetime, timezone
from typing import Dict, List, Tuple

import boto3
import duckdb
from botocore.exceptions import ClientError
from botocore.config import Config as BotoConfig
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from qdrant_client import QdrantClient, models
from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

try:
    from phoenix.otel import register

    register(project_name="tui-agent", auto_instrument=True)
except Exception:
    # Tracing is optional at runtime; the app should keep running without it.
    pass


load_dotenv()
console = Console()


class AppConfig:
    """Configuration loaded from environment variables."""

    def __init__(self) -> None:
        self.lm_studio_host = os.getenv("LM_STUDIO_HOST", "http://localhost:1234")
        lm_host = self.lm_studio_host.rstrip("/")
        if not lm_host.endswith("/v1"):
            lm_host = f"{lm_host}/v1"

        # This public agent is LM Studio-only by design.
        self.openai_api_key = os.getenv("OPENAI_API_KEY", "lm-studio")
        self.openai_base_url = lm_host
        self.openai_model = os.getenv("OPENAI_MODEL", "")
        self.chat_max_tokens = int(os.getenv("CHAT_MAX_TOKENS", "1024"))
        self.model_context_window = int(os.getenv("MODEL_CONTEXT_WINDOW", "4096"))

        self.qdrant_host = os.getenv("QDRANT_HOST", "")
        self.qdrant_collection = os.getenv("QDRANT_COLLECTION", "docs")
        self.lm_studio_embedding_model = os.getenv("LM_STUDIO_EMBEDDING_MODEL", "text-embedding-nomic-embed-text-v1.5")

        self.s3_endpoint = os.getenv("S3_ENDPOINT", "")
        self.s3_access_key = os.getenv("S3_ACCESS_KEY", "")
        self.s3_secret_key = os.getenv("S3_SECRET_KEY", "")
        self.s3_bucket = os.getenv("S3_BUCKET", "")
        self.s3_conversation_bucket = os.getenv("S3_CONVERSATION_BUCKET", "")
        self.s3_addressing_style = os.getenv("S3_ADDRESSING_STYLE", "path")

        self.duckdb_path = os.getenv("DUCKDB_PATH", "agent_memory.duckdb")
        self.top_k = int(os.getenv("RAG_TOP_K", "5"))

    def validate(self) -> List[str]:
        missing = []
        required = {
            "OPENAI_API_KEY": self.openai_api_key,
            "QDRANT_HOST": self.qdrant_host,
            "QDRANT_COLLECTION": self.qdrant_collection,
            "LM_STUDIO_HOST": self.lm_studio_host,
            "LM_STUDIO_EMBEDDING_MODEL": self.lm_studio_embedding_model,
            "S3_ENDPOINT": self.s3_endpoint,
            "S3_ACCESS_KEY": self.s3_access_key,
            "S3_SECRET_KEY": self.s3_secret_key,
            "S3_BUCKET": self.s3_bucket,
            "S3_CONVERSATION_BUCKET": self.s3_conversation_bucket,
        }
        for key, value in required.items():
            if not value:
                missing.append(key)
        return missing


def chunk_markdown(text: str, chunk_size: int = 1200, overlap: int = 150) -> List[str]:
    """Split markdown text into overlapping chunks for embedding."""
    if not text:
        return []

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(0, end - overlap)
    return chunks


class DuckDBStore:
    """Stores conversation history and long-term memory in DuckDB."""

    def __init__(self, db_path: str) -> None:
        self.conn = duckdb.connect(db_path)
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS conversations (
                conversation_id VARCHAR PRIMARY KEY,
                title VARCHAR,
                created_at TIMESTAMP,
                updated_at TIMESTAMP
            )
            """
        )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS messages (
                message_id VARCHAR PRIMARY KEY,
                conversation_id VARCHAR,
                role VARCHAR,
                content TEXT,
                created_at TIMESTAMP
            )
            """
        )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS context_memory (
                memory_id VARCHAR PRIMARY KEY,
                memory_key VARCHAR,
                memory_value TEXT,
                created_at TIMESTAMP
            )
            """
        )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS rag_documents (
                doc_id VARCHAR PRIMARY KEY,
                source_key VARCHAR,
                chunk_index INTEGER,
                ingested_at TIMESTAMP
            )
            """
        )

    def create_conversation(self, title: str = "New Conversation") -> str:
        conversation_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc)
        self.conn.execute(
            "INSERT INTO conversations VALUES (?, ?, ?, ?)",
            [conversation_id, title, now, now],
        )
        return conversation_id

    def append_message(self, conversation_id: str, role: str, content: str) -> None:
        now = datetime.now(timezone.utc)
        self.conn.execute(
            "INSERT INTO messages VALUES (?, ?, ?, ?, ?)",
            [str(uuid.uuid4()), conversation_id, role, content, now],
        )
        self.conn.execute(
            "UPDATE conversations SET updated_at = ? WHERE conversation_id = ?",
            [now, conversation_id],
        )

    def add_memory(self, key: str, value: str) -> None:
        now = datetime.now(timezone.utc)
        self.conn.execute(
            "INSERT INTO context_memory VALUES (?, ?, ?, ?)",
            [str(uuid.uuid4()), key, value, now],
        )

    def search_memory(self, query: str, limit: int = 5) -> List[Tuple[str, str]]:
        rows = self.conn.execute(
            """
            SELECT memory_key, memory_value
            FROM context_memory
            WHERE lower(memory_key) LIKE lower(?)
               OR lower(memory_value) LIKE lower(?)
            ORDER BY created_at DESC
            LIMIT ?
            """,
            [f"%{query}%", f"%{query}%", limit],
        ).fetchall()
        return rows

    def get_messages(self, conversation_id: str) -> List[Tuple[str, str, datetime]]:
        rows = self.conn.execute(
            """
            SELECT role, content, created_at
            FROM messages
            WHERE conversation_id = ?
            ORDER BY created_at ASC
            """,
            [conversation_id],
        ).fetchall()
        return rows

    def run_select_query(self, query: str) -> Tuple[List[str], List[Tuple]]:
        if not query.strip().lower().startswith("select"):
            raise ValueError("Only SELECT queries are allowed in /sql for safety.")
        result = self.conn.execute(query)
        columns = [d[0] for d in result.description]
        rows = result.fetchall()
        return columns, rows

    def track_rag_chunk(self, source_key: str, chunk_index: int) -> None:
        now = datetime.now(timezone.utc)
        self.conn.execute(
            "INSERT INTO rag_documents VALUES (?, ?, ?, ?)",
            [str(uuid.uuid4()), source_key, chunk_index, now],
        )


class S3Manager:
    """Handles document and conversation operations in S3-compatible storage."""

    def __init__(self, endpoint: str, access_key: str, secret_key: str, addressing_style: str = "path") -> None:
        boto_cfg = BotoConfig(
            signature_version="s3v4",
            s3={"addressing_style": addressing_style},
        )
        self.client = boto3.client(
            "s3",
            endpoint_url=endpoint,
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            config=boto_cfg,
        )

    def list_markdown_objects(self, bucket: str, prefix: str) -> List[str]:
        keys = []
        paginator = self.client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
            for obj in page.get("Contents", []):
                key = obj["Key"]
                if key.lower().endswith((".md", ".markdown")):
                    keys.append(key)
        return keys

    def download_text(self, bucket: str, key: str) -> str:
        response = self.client.get_object(Bucket=bucket, Key=key)
        return response["Body"].read().decode("utf-8", errors="ignore")

    def upload_text(self, bucket: str, key: str, content: str) -> None:
        self.client.put_object(
            Bucket=bucket,
            Key=key,
            Body=content.encode("utf-8"),
            ContentType="text/markdown",
        )

    def upload_file(self, file_path: str, bucket: str, key: str) -> None:
        self.client.upload_file(file_path, bucket, key)

    def download_file(self, bucket: str, key: str, local_file_path: str) -> None:
        self.client.download_file(bucket, key, local_file_path)


class QdrantRAG:
    """RAG ingestion and retrieval from Qdrant using LM Studio embeddings."""

    def __init__(self, host: str, collection_name: str, embeddings: OpenAIEmbeddings) -> None:
        if host.startswith("http://") or host.startswith("https://"):
            self.client = QdrantClient(url=host)
        else:
            self.client = QdrantClient(host=host)
        self.collection_name = collection_name
        self.embeddings = embeddings
        self._collection_ready = False

    def _ensure_collection_exists(self) -> None:
        if self._collection_ready:
            return

        try:
            if hasattr(self.client, "collection_exists") and self.client.collection_exists(self.collection_name):
                self._collection_ready = True
                return
            self.client.get_collection(self.collection_name)
            self._collection_ready = True
            return
        except Exception:
            pass

        vector_probe = self.embeddings.embed_query("dimension_probe")
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=models.VectorParams(
                size=len(vector_probe),
                distance=models.Distance.COSINE,
            ),
        )
        self._collection_ready = True

    def ingest_markdown(self, source_key: str, markdown_text: str) -> int:
        self._ensure_collection_exists()
        chunks = chunk_markdown(markdown_text)
        if not chunks:
            return 0

        vectors = self.embeddings.embed_documents(chunks)
        points = []
        for i, (chunk, vector) in enumerate(zip(chunks, vectors)):
            points.append(
                models.PointStruct(
                    id=str(uuid.uuid4()),
                    vector=vector,
                    payload={
                        "source_key": source_key,
                        "chunk_index": i,
                        "text": chunk,
                    },
                )
            )

        self.client.upsert(collection_name=self.collection_name, points=points)
        return len(points)

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, str]]:
        self._ensure_collection_exists()
        vector = self.embeddings.embed_query(query)
        if hasattr(self.client, "search"):
            results = self.client.search(
                collection_name=self.collection_name,
                query_vector=vector,
                limit=top_k,
                with_payload=True,
            )
        else:
            queried = self.client.query_points(
                collection_name=self.collection_name,
                query=vector,
                limit=top_k,
                with_payload=True,
            )
            results = queried.points

        hits: List[Dict[str, str]] = []
        for item in results:
            payload = item.payload or {}
            hits.append(
                {
                    "source_key": str(payload.get("source_key", "unknown")),
                    "text": str(payload.get("text", "")),
                }
            )
        return hits


class LangChainChatAgent:
    """LangChain-driven chat behavior that combines RAG and memory context."""

    def __init__(self, llm: ChatOpenAI, rag: QdrantRAG, db: DuckDBStore, top_k: int = 5) -> None:
        self.llm = llm
        self.rag = rag
        self.db = db
        self.top_k = top_k

    async def answer_stream(self, question: str, conversation_id: str) -> str:
        rag_hits = self.rag.retrieve(question, top_k=self.top_k)
        memories = self.db.search_memory(question, limit=5)

        context_sections = []
        for idx, hit in enumerate(rag_hits, start=1):
            context_sections.append(
                f"[{idx}] Source: {hit['source_key']}\n{hit['text']}"
            )

        memory_sections = []
        for key, value in memories:
            memory_sections.append(f"- {key}: {value}")

        system_prompt = (
            "You are a helpful assistant that answers using provided context when available. "
            "If context is missing, say so and provide a best-effort answer.\n\n"
            "RAG Context:\n"
            f"{chr(10).join(context_sections) if context_sections else 'No relevant RAG context found.'}\n\n"
            "Long-Term Memory:\n"
            f"{chr(10).join(memory_sections) if memory_sections else 'No memory entries matched.'}"
        )

        self.db.append_message(conversation_id, "user", question)

        full_response = ""
        with Live(Markdown(full_response), console=console, refresh_per_second=15) as live:
            async for chunk in self.llm.astream([
                SystemMessage(content=system_prompt),
                HumanMessage(content=question),
            ]):
                token = chunk.content if isinstance(chunk.content, str) else ""
                if token:
                    full_response += token
                    live.update(Markdown(full_response))

        self.db.append_message(conversation_id, "assistant", full_response)
        console.print(Panel(Markdown(full_response), title="[bold green]LLM Output", border_style="green"))
        return full_response


class TUIAgentApp:
    """Rich-based TUI app with command tools and conversational loop."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.db = DuckDBStore(config.duckdb_path)

        self.embeddings = OpenAIEmbeddings(
            model=config.lm_studio_embedding_model,
            api_key="lm-studio",
            base_url=config.openai_base_url,
            check_embedding_ctx_length=False,
        )
        self.rag = QdrantRAG(config.qdrant_host, config.qdrant_collection, self.embeddings)
        self.s3 = S3Manager(
            config.s3_endpoint,
            config.s3_access_key,
            config.s3_secret_key,
            config.s3_addressing_style,
        )

        self.llm = ChatOpenAI(
            model=config.openai_model,
            api_key=config.openai_api_key,
            base_url=config.openai_base_url,
            temperature=0.4,
            max_tokens=config.chat_max_tokens,
            streaming=True,
        )
        self.chat_agent = LangChainChatAgent(self.llm, self.rag, self.db, top_k=config.top_k)
        self.current_conversation_id = self.db.create_conversation("TUI Session")

    def print_help(self) -> None:
        help_text = """
### Commands
- `/help` Show this help message
- `/new [title]` Start a new conversation (UUID is auto-generated)
- `/export` Export current conversation JSON to S3 conversation bucket
- `/ingest <s3_prefix>` Ingest markdown documents from S3 prefix into Qdrant
- `/upload <local_file.md> <s3_key>` Upload local markdown file to S3 bucket
- `/download <s3_key> <local_file.md>` Download markdown file from S3 bucket to local path
- `/sql <SELECT ...>` Run read-only SELECT query on DuckDB and print results
- `/remember <key> | <value>` Save long-term memory in DuckDB
- `/memsearch <text>` Search long-term memory entries
- `/history` Show current conversation history from DuckDB
- `/exit` Exit app

Any text not starting with `/` is treated as a chat message.
        """
        console.print(Panel(Markdown(help_text), title="[bold cyan]TUI Agent Help", border_style="cyan"))

    def parse_command(self, user_input: str) -> Tuple[str, str]:
        parts = user_input.strip().split(" ", 1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""
        return cmd, arg

    def export_conversation_to_s3(self) -> None:
        messages = self.db.get_messages(self.current_conversation_id)
        payload = {
            "conversation_id": self.current_conversation_id,
            "exported_at": datetime.now(timezone.utc).isoformat(),
            "messages": [
                {"role": role, "content": content, "created_at": ts.isoformat()}
                for role, content, ts in messages
            ],
        }
        key = f"conversations/{self.current_conversation_id}.json"
        self.s3.upload_text(self.config.s3_conversation_bucket, key, json.dumps(payload, ensure_ascii=True, indent=2))
        console.print(f"[green]Conversation exported:[/green] s3://{self.config.s3_conversation_bucket}/{key}")

    def ingest_from_s3_prefix(self, prefix: str) -> None:
        if not prefix:
            console.print("[red]Usage:[/red] /ingest <s3_prefix>")
            return

        keys = self.s3.list_markdown_objects(self.config.s3_bucket, prefix)
        if not keys:
            console.print(f"[yellow]No markdown files found under prefix:[/yellow] {prefix}")
            return

        total_chunks = 0
        for key in keys:
            try:
                text = self.s3.download_text(self.config.s3_bucket, key)
                count = self.rag.ingest_markdown(key, text)
                for i in range(count):
                    self.db.track_rag_chunk(key, i)
                total_chunks += count
                console.print(f"[green]Ingested[/green] {key} -> {count} chunks")
            except ClientError as ex:
                console.print(f"[red]S3 error ingesting {key}:[/red] {ex}")
            except Exception as ex:
                console.print(f"[red]Error ingesting {key}:[/red] {ex}")

        console.print(f"[bold green]Done.[/bold green] Total chunks added to Qdrant: {total_chunks}")

    def upload_markdown_to_s3(self, args: str) -> None:
        tokens = args.split(" ", 1)
        if len(tokens) != 2:
            console.print("[red]Usage:[/red] /upload <local_file.md> <s3_key>")
            return

        local_file = tokens[0].strip()
        s3_key = tokens[1].strip()

        if not os.path.exists(local_file):
            console.print(f"[red]File not found:[/red] {local_file}")
            return

        self.s3.upload_file(local_file, self.config.s3_bucket, s3_key)
        console.print(f"[green]Uploaded:[/green] {local_file} -> s3://{self.config.s3_bucket}/{s3_key}")

    def download_markdown_from_s3(self, args: str) -> None:
        tokens = args.split(" ", 1)
        if len(tokens) != 2:
            console.print("[red]Usage:[/red] /download <s3_key> <local_file.md>")
            return

        s3_key = tokens[0].strip()
        local_file = tokens[1].strip()
        local_dir = os.path.dirname(local_file)
        if local_dir:
            os.makedirs(local_dir, exist_ok=True)

        try:
            self.s3.download_file(self.config.s3_bucket, s3_key, local_file)
            console.print(f"[green]Downloaded:[/green] s3://{self.config.s3_bucket}/{s3_key} -> {local_file}")
        except ClientError as ex:
            console.print(f"[red]S3 download error:[/red] {ex}")
        except Exception as ex:
            console.print(f"[red]Download error:[/red] {ex}")

    def run_sql(self, query: str) -> None:
        if not query:
            console.print("[red]Usage:[/red] /sql <SELECT ...>")
            return
        try:
            columns, rows = self.db.run_select_query(query)
            table = Table(title="DuckDB Query Results")
            for col in columns:
                table.add_column(str(col))
            for row in rows[:200]:
                table.add_row(*[str(v) for v in row])
            console.print(table)
            if len(rows) > 200:
                console.print(f"[yellow]Showing first 200 rows of {len(rows)}[/yellow]")
        except Exception as ex:
            console.print(f"[red]SQL Error:[/red] {ex}")

    def remember(self, arg: str) -> None:
        if "|" not in arg:
            console.print("[red]Usage:[/red] /remember <key> | <value>")
            return
        key, value = arg.split("|", 1)
        key = key.strip()
        value = value.strip()
        if not key or not value:
            console.print("[red]Both key and value are required.[/red]")
            return
        self.db.add_memory(key, value)
        console.print(f"[green]Memory stored.[/green] key={key}")

    def memsearch(self, query: str) -> None:
        if not query:
            console.print("[red]Usage:[/red] /memsearch <text>")
            return

        rows = self.db.search_memory(query)
        table = Table(title=f"Memory search: {query}")
        table.add_column("memory_key")
        table.add_column("memory_value")
        for key, value in rows:
            table.add_row(str(key), str(value))
        console.print(table)

    def show_history(self) -> None:
        rows = self.db.get_messages(self.current_conversation_id)
        if not rows:
            console.print("[yellow]No messages in current conversation.[/yellow]")
            return

        table = Table(title=f"Conversation {self.current_conversation_id}")
        table.add_column("role")
        table.add_column("created_at")
        table.add_column("content")
        for role, content, created_at in rows:
            shortened = content if len(content) <= 120 else f"{content[:117]}..."
            table.add_row(role, created_at.isoformat(), shortened)
        console.print(table)

    async def handle_command(self, user_input: str) -> bool:
        cmd, arg = self.parse_command(user_input)

        if cmd in ("/exit", "/quit"):
            return False
        if cmd == "/help":
            self.print_help()
        elif cmd == "/new":
            title = arg or "New Conversation"
            self.current_conversation_id = self.db.create_conversation(title)
            console.print(f"[green]New conversation:[/green] {self.current_conversation_id}")
        elif cmd == "/export":
            self.export_conversation_to_s3()
        elif cmd == "/ingest":
            self.ingest_from_s3_prefix(arg)
        elif cmd == "/upload":
            self.upload_markdown_to_s3(arg)
        elif cmd == "/download":
            self.download_markdown_from_s3(arg)
        elif cmd == "/sql":
            self.run_sql(arg)
        elif cmd == "/remember":
            self.remember(arg)
        elif cmd == "/memsearch":
            self.memsearch(arg)
        elif cmd == "/history":
            self.show_history()
        else:
            console.print(f"[red]Unknown command:[/red] {cmd}. Use /help")
        return True

    async def run(self) -> None:
        console.print("[bold yellow]LangChain TUI Agent started. Type /help for commands.[/bold yellow]")
        console.print(f"[bold cyan]Conversation ID:[/bold cyan] {self.current_conversation_id}")

        running = True
        while running:
            try:
                user_input = console.input("\n[bold magenta]You:[/bold magenta] ").strip()
                if not user_input:
                    continue

                # Allow a natural exit without slash (exit/quit).
                if user_input.lower() in ("exit", "quit"):
                    running = False
                    continue

                if user_input.startswith("/"):
                    running = await self.handle_command(user_input)
                    continue

                await self.chat_agent.answer_stream(user_input, self.current_conversation_id)
            except KeyboardInterrupt:
                running = False
            except Exception as ex:
                console.print(f"[red]Runtime error:[/red] {ex}")

        console.print("[bold yellow]Goodbye![/bold yellow]")


async def main() -> None:
    config = AppConfig()
    missing = config.validate()
    if missing:
        console.print("[bold red]Missing required environment variables:[/bold red]")
        for name in missing:
            console.print(f" - {name}")
        return

    app = TUIAgentApp(config)
    app.print_help()
    await app.run()


if __name__ == "__main__":
    asyncio.run(main())
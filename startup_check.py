import os
import sys
from pathlib import Path
from typing import Tuple
from urllib import error, request

import boto3
from botocore.config import Config as BotoConfig
from botocore.exceptions import ClientError
from dotenv import load_dotenv


def normalize_lm_studio_base(host: str) -> str:
    host = (host or "http://localhost:1234").rstrip("/")
    if not host.endswith("/v1"):
        host = f"{host}/v1"
    return host


def http_reachable(url: str, timeout: int = 5) -> Tuple[bool, str]:
    try:
        req = request.Request(url, method="GET")
        with request.urlopen(req, timeout=timeout) as resp:
            return True, f"HTTP {resp.status}"
    except error.HTTPError as ex:
        # A non-2xx code still confirms the service is reachable.
        return True, f"HTTP {ex.code}"
    except Exception as ex:
        return False, str(ex)


def status_line(name: str, ok: bool, detail: str) -> None:
    prefix = "[OK]" if ok else "[FAIL]"
    print(f"{prefix} {name}: {detail}")


def ensure_bucket(s3_client, bucket_name: str) -> Tuple[bool, str]:
    try:
        s3_client.head_bucket(Bucket=bucket_name)
        return True, "already exists"
    except ClientError:
        try:
            s3_client.create_bucket(Bucket=bucket_name)
            return True, "created"
        except Exception as ex:
            return False, str(ex)
    except Exception as ex:
        return False, str(ex)


def main() -> int:
    env_path = Path(__file__).with_name(".env")
    if env_path.exists():
        load_dotenv(dotenv_path=env_path)
    else:
        load_dotenv()

    lm_studio_host = os.getenv("LM_STUDIO_HOST", "http://localhost:1234")
    lm_base = normalize_lm_studio_base(lm_studio_host)
    qdrant_host = os.getenv("QDRANT_HOST", "http://localhost:6333").rstrip("/")
    phoenix_host = os.getenv("PHOENIX_HOST", "http://localhost:6006").rstrip("/")

    s3_endpoint = os.getenv("S3_ENDPOINT", "http://localhost:9000")
    s3_access_key = os.getenv("S3_ACCESS_KEY", "")
    s3_secret_key = os.getenv("S3_SECRET_KEY", "")
    s3_bucket = os.getenv("S3_BUCKET", "documents")
    s3_conversation_bucket = os.getenv("S3_CONVERSATION_BUCKET", "conversations")
    s3_addressing_style = os.getenv("S3_ADDRESSING_STYLE", "path")

    print("Checking services (without docker-compose actions)...")

    lm_ok, lm_detail = http_reachable(f"{lm_base}/models")
    status_line("LM Studio", lm_ok, f"{lm_base}/models -> {lm_detail}")

    qdrant_ok, qdrant_detail = http_reachable(f"{qdrant_host}/collections")
    status_line("Qdrant", qdrant_ok, f"{qdrant_host}/collections -> {qdrant_detail}")

    phoenix_ok, phoenix_detail = http_reachable(phoenix_host)
    status_line("Arize Phoenix", phoenix_ok, f"{phoenix_host} -> {phoenix_detail}")

    boto_cfg = BotoConfig(
        signature_version="s3v4",
        s3={"addressing_style": s3_addressing_style},
    )

    s3_ok = True
    try:
        s3_client = boto3.client(
            "s3",
            endpoint_url=s3_endpoint,
            aws_access_key_id=s3_access_key,
            aws_secret_access_key=s3_secret_key,
            config=boto_cfg,
        )
        s3_client.list_buckets()
        status_line("S3/MinIO", True, f"connected to {s3_endpoint}")

        ok_docs, detail_docs = ensure_bucket(s3_client, s3_bucket)
        status_line("Bucket documents", ok_docs, f"{s3_bucket}: {detail_docs}")
        s3_ok = s3_ok and ok_docs

        ok_conv, detail_conv = ensure_bucket(s3_client, s3_conversation_bucket)
        status_line("Bucket conversations", ok_conv, f"{s3_conversation_bucket}: {detail_conv}")
        s3_ok = s3_ok and ok_conv
    except Exception as ex:
        s3_ok = False
        status_line("S3/MinIO", False, str(ex))

    all_ok = lm_ok and qdrant_ok and phoenix_ok and s3_ok
    if all_ok:
        print("\nAll checks passed. Services are reachable and buckets are ready.")
        return 0

    print("\nSome checks failed. Verify the failing services above.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

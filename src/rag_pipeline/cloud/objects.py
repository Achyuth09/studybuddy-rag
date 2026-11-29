"""S3-compatible object storage for PDFs and extracted images (R2/S3/MinIO)."""

from __future__ import annotations

import boto3
from botocore.client import Config

from rag_pipeline.cloud.config import (
    s3_access_key,
    s3_bucket,
    s3_endpoint_url,
    s3_region,
    s3_secret_key,
)


def _client():
    kwargs = {
        "service_name": "s3",
        "aws_access_key_id": s3_access_key(),
        "aws_secret_access_key": s3_secret_key(),
        "region_name": s3_region(),
        "config": Config(signature_version="s3v4"),
    }
    endpoint = s3_endpoint_url()
    if endpoint:
        kwargs["endpoint_url"] = endpoint
    return boto3.client(**kwargs)


def put_bytes(key: str, data: bytes, content_type: str = "application/octet-stream") -> str:
    client = _client()
    client.put_object(
        Bucket=s3_bucket(),
        Key=key,
        Body=data,
        ContentType=content_type,
    )
    return key


def get_bytes(key: str) -> bytes:
    client = _client()
    resp = client.get_object(Bucket=s3_bucket(), Key=key)
    return resp["Body"].read()


def delete_prefix(prefix: str) -> None:
    client = _client()
    bucket = s3_bucket()
    continuation = None
    while True:
        kwargs = {"Bucket": bucket, "Prefix": prefix}
        if continuation:
            kwargs["ContinuationToken"] = continuation
        resp = client.list_objects_v2(**kwargs)
        objects = [{"Key": item["Key"]} for item in resp.get("Contents") or []]
        if objects:
            client.delete_objects(Bucket=bucket, Delete={"Objects": objects})
        if not resp.get("IsTruncated"):
            break
        continuation = resp.get("NextContinuationToken")


def raw_key(user_id: str, document_id: str, file_name: str) -> str:
    safe = file_name.replace("\\", "_").replace("/", "_")
    return f"users/{user_id}/raw/{document_id}/{safe}"


def image_key(user_id: str, document_id: str, name: str) -> str:
    safe = name.replace("\\", "_").replace("/", "_")
    return f"users/{user_id}/images/{document_id}/{safe}"

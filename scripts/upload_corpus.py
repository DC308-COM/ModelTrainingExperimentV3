#!/usr/bin/env python3
"""Upload the merged corpus to Lab S3 via the scoped ingress credential.
Reads creds from a local JSON file (never prints them). Multipart upload,
then verifies remote size and reports path/bytes/lines/sha256."""
import sys, json, hashlib, os
import boto3
from boto3.s3.transfer import TransferConfig

file_path, creds_path = sys.argv[1], sys.argv[2]
c = json.load(open(creds_path))
s3 = boto3.client("s3",
                  aws_access_key_id=c["access_key_id"],
                  aws_secret_access_key=c["secret_access_key"],
                  region_name=c.get("region", "us-east-1"))
bucket = c["bucket"]
key = "corpus/combined_full_corpus.jsonl"

h = hashlib.sha256(); lines = 0
with open(file_path, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk); lines += chunk.count(b"\n")
size = os.path.getsize(file_path)
print("LOCAL bytes=%d lines=%d sha256=%s" % (size, lines, h.hexdigest()), flush=True)

cfg = TransferConfig(multipart_threshold=100*1024*1024,
                     multipart_chunksize=100*1024*1024,
                     max_concurrency=4, use_threads=True)
print("UPLOADING s3://%s/%s ..." % (bucket, key), flush=True)
s3.upload_file(file_path, bucket, key, Config=cfg)
head = s3.head_object(Bucket=bucket, Key=key)
print("S3_PATH=s3://%s/%s" % (bucket, key), flush=True)
print("BYTES=%d REMOTE_BYTES=%d MATCH=%s" % (size, head["ContentLength"], size == head["ContentLength"]), flush=True)
print("LINES=%d" % lines, flush=True)
print("SHA256=%s" % h.hexdigest(), flush=True)
print("UPLOAD_DONE", flush=True)

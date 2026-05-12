import boto3
from botocore.client import Config

MINIO_ENDPOINT   = "http://localhost:19000"
MINIO_ACCESS_KEY = "minioadmin"
MINIO_SECRET_KEY = "minioadmin"
BUCKET_NAME      = "models"


def get_s3_client(
    endpoint:   str = MINIO_ENDPOINT,
    access_key: str = MINIO_ACCESS_KEY,
    secret_key: str = MINIO_SECRET_KEY,
):
    return boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        config=Config(signature_version="s3v4"),
        region_name="us-east-1",
    )


def ensure_bucket(client, bucket: str = BUCKET_NAME) -> None:
    existing = [b["Name"] for b in client.list_buckets()["Buckets"]]
    if bucket not in existing:
        client.create_bucket(Bucket=bucket)
        print(f'Bucket "{bucket}" created.')
    else:
        print(f'Bucket "{bucket}" already exists.')


def upload_model(local_path: str, s3_key: str, bucket: str = BUCKET_NAME) -> None:
    client = get_s3_client()
    ensure_bucket(client, bucket)
    client.upload_file(local_path, bucket, s3_key)
    print(f"Uploaded {local_path} to s3://{bucket}/{s3_key}")


def download_model(s3_key: str, local_path: str, bucket: str = BUCKET_NAME) -> None:
    client = get_s3_client()
    client.download_file(bucket, s3_key, local_path)
    print(f"Downloaded s3://{bucket}/{s3_key} to {local_path}")

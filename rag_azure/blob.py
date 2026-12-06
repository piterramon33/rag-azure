"""Source documents in Azure Blob Storage.

Authentication is keyless: DefaultAzureCredential picks up the Container App's
managed identity in Azure and your `az login` session on a laptop.
"""
from pathlib import Path

DOC_EXTS = {".pdf", ".md", ".txt"}


def _container_client(account_url: str, container: str):
    from azure.identity import DefaultAzureCredential
    from azure.storage.blob import BlobServiceClient

    return BlobServiceClient(account_url, credential=DefaultAzureCredential()).get_container_client(container)


def download_container(account_url: str, container: str, dest: str, client=None) -> int:
    """Copy every document blob into `dest` (flat) and return how many were copied."""
    client = client or _container_client(account_url, container)
    dest_dir = Path(dest)
    dest_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for blob in client.list_blobs():
        name = Path(blob.name).name  # drop any virtual folder: never write outside dest
        if Path(name).suffix.lower() not in DOC_EXTS:
            continue
        (dest_dir / name).write_bytes(client.download_blob(blob.name).readall())
        n += 1
    return n


def upload_folder(account_url: str, container: str, folder: str, client=None) -> int:
    client = client or _container_client(account_url, container)
    n = 0
    for path in sorted(Path(folder).rglob("*")):
        if path.is_file() and path.suffix.lower() in DOC_EXTS:
            client.upload_blob(path.name, path.read_bytes(), overwrite=True)
            n += 1
    return n

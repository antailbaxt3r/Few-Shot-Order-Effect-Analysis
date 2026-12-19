"""Mirror the persistent ROOT folder to a private Hugging Face dataset repo.

Colab works on fast local disk; this module restores ROOT from the repo at
start-up and uploads it (one commit) every few minutes and at the end. On a
restart, shards pulled from the repo still go through full validation, so an
interrupted upload can never be mistaken for a complete shard.

The token comes from the HF_TOKEN environment variable (on Colab: the HF_TOKEN
secret) and is never printed.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

# Never upload temporary files, isolated invalid shards or private run caches.
IGNORE = ["**/.*partial*", "**/*.tmp", "**/invalid/**", "**/__pycache__/**"]


def default_repo(token: str | None = None) -> str:
    """``<username>/order-effect-runs`` for the account that owns the token."""
    from huggingface_hub import whoami

    return f"{whoami(token=token)['name']}/order-effect-runs"


class HubSync:
    """Pull/push ROOT to a private dataset repo, with a minimum interval between pushes."""

    def __init__(self, repo_id: str, root: Path, every_s: float = 120.0, token: str | None = None):
        from huggingface_hub import HfApi

        self.repo_id, self.root, self.every_s = repo_id, Path(root), every_s
        self.api = HfApi(token=token)
        self.api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
        if not self.api.repo_info(repo_id, repo_type="dataset").private:
            raise RuntimeError(f"{repo_id} is public; this repo stores review text and must stay private")
        self.last_push = 0.0

    def pull(self) -> None:
        """Download everything except shards into ROOT (local files are overwritten by the repo copy)."""
        from huggingface_hub import snapshot_download

        self.root.mkdir(parents=True, exist_ok=True)
        snapshot_download(self.repo_id, repo_type="dataset", local_dir=self.root, token=self.api.token,
                          ignore_patterns=["source/**", "shards/**"])
        print(f"pulled {self.repo_id} into {self.root}", file=sys.stderr, flush=True)

    def pull_shards(self, folders: list[str]) -> None:
        """Download only the named shard folders that are not complete here.

        All runs together hold thousands of small files; checking every one hits the Hub's rate limit.
        """
        from huggingface_hub import snapshot_download

        missing = [f for f in folders if len(list((self.root / "shards" / f).glob("*.npz"))) < 24]
        if missing:
            snapshot_download(self.repo_id, repo_type="dataset", local_dir=self.root, token=self.api.token,
                              allow_patterns=[f"shards/{f}/*" for f in missing])
            print(f"pulled shards of {len(missing)} group(s)", file=sys.stderr, flush=True)

    def push(self, message: str = "sync run state", force: bool = False) -> bool:
        """Upload ROOT as one commit unless the last push was under ``every_s`` ago."""
        if not force and time.monotonic() - self.last_push < self.every_s:
            return False
        self.api.upload_folder(folder_path=self.root, repo_id=self.repo_id, repo_type="dataset",
                               ignore_patterns=IGNORE, commit_message=message)
        self.last_push = time.monotonic()
        print(f"pushed run state to https://huggingface.co/datasets/{self.repo_id}", file=sys.stderr, flush=True)
        return True

    def push_source(self, archive: Path) -> None:
        """Store the source ZIP in the repo so Colab can fetch it without Google Drive."""
        self.api.upload_file(path_or_fileobj=str(archive), path_in_repo=f"source/{Path(archive).name}",
                             repo_id=self.repo_id, repo_type="dataset", commit_message="upload source archive")
        print(f"uploaded {Path(archive).name} to {self.repo_id}/source/", file=sys.stderr, flush=True)

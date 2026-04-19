"""Concrete ``DocumentSource`` implementations."""

from __future__ import annotations

import mimetypes
from dataclasses import dataclass
from pathlib import Path

import httpx


@dataclass(frozen=True)
class FileSource:
    path: Path
    mime_type: str

    @property
    def name(self) -> str:
        return self.path.name

    async def read_bytes(self) -> bytes:
        return self.path.read_bytes()

    @classmethod
    def from_path(cls, path: str | Path) -> FileSource:
        p = Path(path)
        mt, _ = mimetypes.guess_type(str(p))
        return cls(path=p, mime_type=mt or "application/octet-stream")


@dataclass(frozen=True)
class InMemorySource:
    data: bytes
    mime_type: str
    name: str = "<in-memory>"

    async def read_bytes(self) -> bytes:
        return self.data


@dataclass(frozen=True)
class HttpSource:
    url: str
    mime_type: str = "text/html"

    @property
    def name(self) -> str:
        return self.url

    async def read_bytes(self) -> bytes:
        async with httpx.AsyncClient(follow_redirects=True, timeout=30.0) as client:
            resp = await client.get(self.url)
            resp.raise_for_status()
            return resp.content

"""Parser registry — picks a Parser by MIME type."""

from __future__ import annotations

from legal_rag.ingestion.parsers.pdf_parser import PdfParser
from legal_rag.ingestion.protocols import Parser


class ParserRegistry:
    def __init__(self) -> None:
        self._parsers: dict[str, Parser] = {}

    def register(self, parser: Parser) -> None:
        for mt in parser.handles_mime_types:
            self._parsers[mt] = parser

    def get(self, mime_type: str) -> Parser | None:
        return self._parsers.get(mime_type)

    def must_get(self, mime_type: str) -> Parser:
        p = self.get(mime_type)
        if p is None:
            raise KeyError(f"No parser registered for MIME type: {mime_type!r}")
        return p


def default_registry() -> ParserRegistry:
    reg = ParserRegistry()
    reg.register(PdfParser())
    return reg

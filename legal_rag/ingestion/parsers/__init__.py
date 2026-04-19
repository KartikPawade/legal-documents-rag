"""Format parsers. Register new formats by adding a module here."""

from legal_rag.ingestion.parsers.pdf_parser import PdfParser
from legal_rag.ingestion.parsers.registry import ParserRegistry, default_registry

__all__ = ["ParserRegistry", "PdfParser", "default_registry"]

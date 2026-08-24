import re
from dataclasses import dataclass
from pathlib import Path

import yaml
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import CHUNK_OVERLAP, CHUNK_SIZE, DOCUMENTS_DIR


@dataclass(frozen=True)
class PolicyDocument:
    document_id: str
    title: str
    category: str
    version: str
    document_type: str
    status: str
    effective_date: str
    expiry_date: str | None
    source: str
    source_path: str
    body: str


@dataclass(frozen=True)
class PolicyChunk:
    document_id: str
    title: str
    category: str
    version: str
    document_type: str
    status: str
    effective_date: str
    expiry_date: str | None
    source: str
    source_path: str
    section_title: str
    chunk_index: int
    content: str
    embedding_text: str


def _parse_frontmatter(text: str, path: Path) -> tuple[dict, str]:
    match = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)$", text, re.DOTALL)
    if not match:
        raise ValueError(f"Missing YAML frontmatter: {path}")
    metadata = yaml.safe_load(match.group(1)) or {}
    return metadata, match.group(2).strip()


def load_documents(documents_dir: Path = DOCUMENTS_DIR) -> list[PolicyDocument]:
    documents = []
    for path in sorted(documents_dir.glob("*.md")):
        metadata, body = _parse_frontmatter(path.read_text(encoding="utf-8"), path)
        for key in ("document_id", "title", "category", "version"):
            if not metadata.get(key):
                raise ValueError(f"Missing {key} in {path}")
        documents.append(
            PolicyDocument(
                document_id=str(metadata["document_id"]),
                title=str(metadata["title"]),
                category=str(metadata["category"]),
                version=str(metadata["version"]),
                document_type=str(metadata.get("document_type", "policy")),
                status=str(metadata.get("status", "active")),
                effective_date=str(metadata.get("effective_date", "")),
                expiry_date=(
                    str(metadata.get("expiry_date") or metadata.get("expired_date"))
                    if metadata.get("expiry_date") or metadata.get("expired_date")
                    else None
                ),
                source=str(metadata.get("source", path.name)),
                source_path=str(path.relative_to(documents_dir.parent.parent.parent)),
                body=body,
            )
        )
    return documents


def load_document(path: Path, documents_dir: Path = DOCUMENTS_DIR) -> PolicyDocument:
    """Load one policy document while preserving the same metadata contract as bulk indexing."""
    resolved = path.resolve()
    root = documents_dir.resolve()
    if root not in resolved.parents or resolved.suffix.lower() != ".md":
        raise ValueError("Knowledge source must be a Markdown file inside the documents directory")
    metadata, body = _parse_frontmatter(resolved.read_text(encoding="utf-8"), resolved)
    for key in ("document_id", "title", "category", "version"):
        if not metadata.get(key):
            raise ValueError(f"Missing {key} in {resolved}")
    return PolicyDocument(
        document_id=str(metadata["document_id"]),
        title=str(metadata["title"]),
        category=str(metadata["category"]),
        version=str(metadata["version"]),
        document_type=str(metadata.get("document_type", "policy")),
        status=str(metadata.get("status", "active")),
        effective_date=str(metadata.get("effective_date", "")),
        expiry_date=(
            str(metadata.get("expiry_date") or metadata.get("expired_date"))
            if metadata.get("expiry_date") or metadata.get("expired_date")
            else None
        ),
        source=str(metadata.get("source", resolved.name)),
        source_path=str(resolved.relative_to(root.parent.parent.parent)),
        body=body,
    )


def _markdown_sections(body: str) -> list[tuple[str, str]]:
    sections = []
    current_title = "正文"
    current_lines: list[str] = []
    for line in body.splitlines():
        if line.startswith("#"):
            if current_lines and "\n".join(current_lines).strip():
                sections.append((current_title, "\n".join(current_lines).strip()))
            current_title = line.lstrip("#").strip()
            current_lines = []
        else:
            current_lines.append(line)
    if current_lines and "\n".join(current_lines).strip():
        sections.append((current_title, "\n".join(current_lines).strip()))
    return sections


def chunk_documents(
    documents: list[PolicyDocument],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[PolicyChunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", "；", "，", " ", ""],
    )
    chunks = []
    for document in documents:
        chunk_index = 0
        for section_title, section_content in _markdown_sections(document.body):
            for content in splitter.split_text(section_content):
                content = content.strip()
                if not content:
                    continue
                chunks.append(
                    PolicyChunk(
                        document_id=document.document_id,
                        title=document.title,
                        category=document.category,
                        version=document.version,
                        document_type=document.document_type,
                        status=document.status,
                        effective_date=document.effective_date,
                        expiry_date=document.expiry_date,
                        source=document.source,
                        source_path=document.source_path,
                        section_title=section_title,
                        chunk_index=chunk_index,
                        content=content,
                        embedding_text=(
                            f"文档标题：{document.title}\n"
                            f"章节标题：{section_title}\n\n{content}"
                        ),
                    )
                )
                chunk_index += 1
    return chunks

"""SQLite FTS5 lexical retrieval over a local, provenance-bearing corpus."""
from __future__ import annotations

import re
import sqlite3
import hashlib
from pathlib import Path
from typing import Iterable

from ..config import RetrievalConfig
from ..schemas import (ClaimRetrieval, ClaimResult, EvidenceDocument, RetrievedEvidence,
                       RetrievalResult)

_TOKEN = re.compile(r"[A-Za-z0-9]+|[\u3400-\u4dbf\u4e00-\u9fff]+", re.UNICODE)
_CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+")


def _tokens(text: str) -> list[str]:
    terms = []
    for match in _TOKEN.finditer(text):
        term = match.group(0).casefold()
        if _CJK.fullmatch(term):
            terms.extend(term[i:i + 2] for i in range(len(term) - 1))
            if len(term) == 1:
                terms.append(term)
        else:
            terms.append(term)
    return list(dict.fromkeys(terms))


def _fts_text(text: str) -> str:
    return " ".join(_tokens(text))


def _match_query(text: str, max_chars: int) -> str:
    terms = _tokens(text[:max_chars])[:128]
    return " OR ".join('"' + term.replace('"', '""') + '"' for term in terms)


def _excerpt(text: str, query: str, width: int = 360) -> str:
    folded = text.casefold()
    positions = [folded.find(term) for term in _tokens(query) if folded.find(term) >= 0]
    center = min(positions) if positions else 0
    start = max(0, center - width // 4)
    end = min(len(text), start + width)
    start = max(0, end - width)
    excerpt = text[start:end].strip()
    return ("..." if start else "") + excerpt + ("..." if end < len(text) else "")


def load_corpus(path: str | Path) -> list[EvidenceDocument]:
    corpus_path = Path(path)
    if not corpus_path.is_file():
        return []
    documents = []
    seen = set()
    with corpus_path.open("r", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                document = EvidenceDocument.model_validate_json(line)
            except Exception as error:
                raise ValueError(f"Invalid evidence document at {corpus_path}:{line_no}: {error}") from error
            if document.doc_id in seen:
                raise ValueError(f"Duplicate evidence doc_id '{document.doc_id}' at {corpus_path}:{line_no}")
            if not document.text.strip():
                raise ValueError(f"Evidence document '{document.doc_id}' has empty text")
            seen.add(document.doc_id)
            documents.append(document)
    return documents


class LocalEvidenceIndex:
    def __init__(self, documents: Iterable[EvidenceDocument]):
        self.documents = {document.doc_id: document for document in documents}
        self.connection = sqlite3.connect(":memory:")
        self.connection.execute(
            "CREATE VIRTUAL TABLE evidence USING fts5(doc_id UNINDEXED, title, publisher, source_type, body)"
        )
        self.connection.executemany(
            "INSERT INTO evidence(doc_id, title, publisher, source_type, body) VALUES (?, ?, ?, ?, ?)",
            [(doc.doc_id, doc.title, doc.publisher, doc.source_type, _fts_text(doc.text))
             for doc in self.documents.values()],
        )

    def close(self) -> None:
        self.connection.close()

    def search(self, query: str, top_k: int, max_query_chars: int) -> list[RetrievedEvidence]:
        match = _match_query(query, max_query_chars)
        if not match or top_k <= 0:
            return []
        rows = self.connection.execute(
            "SELECT doc_id, bm25(evidence, 0, 1.5, 1.0, 1.0, 1.0) AS rank_score "
            "FROM evidence WHERE evidence MATCH ? ORDER BY rank_score ASC, doc_id ASC LIMIT ?",
            (match, top_k),
        ).fetchall()
        results = []
        for rank, (doc_id, rank_score) in enumerate(rows, start=1):
            document = self.documents[doc_id]
            results.append(RetrievedEvidence(
                doc_id=doc_id, rank=rank, score=-float(rank_score), title=document.title,
                url=document.url, publisher=document.publisher, published_at=document.published_at,
                collected_at=document.collected_at, source_type=document.source_type,
                license_note=document.license_note, source_group_id=document.source_group_id,
                content_sha256=hashlib.sha256(_fts_text(document.text).encode("utf-8")).hexdigest(),
                excerpt=_excerpt(document.text, query),
            ))
        return results


def run_retrieval(video_id: str, claims: ClaimResult, index: LocalEvidenceIndex,
                  cfg: RetrievalConfig, corpus_sha256: str | None = None) -> RetrievalResult:
    results = []
    for claim in claims.claims:
        results.append(ClaimRetrieval(
            claim_id=claim.claim_id,
            query=claim.text,
            evidence=index.search(claim.text, cfg.top_k, cfg.max_query_chars),
        ))
    return RetrievalResult(video_id=video_id, corpus_sha256=corpus_sha256,
                           n_documents=len(index.documents), claims=results)

# -*- coding: utf-8 -*-
"""custom structure splitter: port of pdf-chunking-lab/src/structure_splitter.py.

Interface: kotaemon BaseSplitter.run(documents: list[Document], **kwargs) -> list[Document].
Sections are detected from markdown headings and heading-like lines; consecutive
paragraphs in the same section form candidate chunks, oversized candidates are
recursively split. Source metadata is preserved on every chunk.
"""
import re
from itertools import groupby

from kotaemon.base import Document
from kotaemon.indices.splitters import BaseSplitter

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$")
_NUMBERED_RE = re.compile(r"^(第[一二三四五六七八九十百\d]+[章节部分]|[一二三四五六七八九十]+、|\d+(\.\d+)*[、.]?)\s*\S")


class StructureSplitter(BaseSplitter):
    chunk_size: int = 500
    overlap: int = 80

    def run(self, documents: list[Document], **kwargs) -> list[Document]:
        output: list[Document] = []
        for doc in documents:
            output.extend(self._split_one(doc))
        return output

    # ---- section detection ----

    @staticmethod
    def _looks_like_heading(line: str) -> bool:
        if not line or len(line) > 40:
            return False
        if _NUMBERED_RE.match(line):
            return True
        if line.endswith(("：", ":")) and len(line) <= 30:
            return True
        return False

    def _to_paragraphs(self, text: str) -> list[tuple[str, tuple[str, ...]]]:
        paragraphs: list[tuple[str, tuple[str, ...]]] = []
        path: list[str] = []
        buf: list[str] = []

        def flush():
            if buf:
                paragraphs.append(("\n".join(buf), tuple(path)))
                buf.clear()

        for raw in text.splitlines():
            line = raw.strip()
            if not line:
                flush()
                continue
            m = _HEADING_RE.match(line)
            if m:
                flush()
                level = len(m.group(1))
                title = m.group(2).strip()
                if level <= 1:
                    path = [title]
                else:
                    path = path[: level - 1] + [title]
                paragraphs.append((line, tuple(path)))
                continue
            if self._looks_like_heading(line):
                flush()
                paragraphs.append((line, tuple(path)))
                continue
            buf.append(raw)
        flush()
        return paragraphs

    # ---- recursive split ----

    def _split_text(self, text: str, size: int, overlap: int) -> list[str]:
        if len(text) <= size:
            return [text]
        for sep in ["\n\n", "\n", "。", "；", "，", " "]:
            if sep not in text:
                continue
            parts = text.split(sep)
            merged: list[str] = []
            cur = ""
            for p in parts:
                cand = (cur + sep + p).strip() if cur else p
                if len(cand) <= size or not cur:
                    cur = cand
                else:
                    merged.append(cur)
                    cur = p
            if cur:
                merged.append(cur)
            if len(merged) > 1:
                out: list[str] = []
                prev = ""
                for piece in merged:
                    if prev and overlap:
                        piece = prev[-overlap:] + sep + piece
                    out.append(piece)
                    prev = piece
                return out
        # hard cut fallback
        step = max(1, size - overlap)
        return [text[i : i + size] for i in range(0, len(text), step)]

    # ---- per document ----

    def _split_one(self, doc: Document) -> list[Document]:
        paragraphs = self._to_paragraphs(doc.text or "")
        chunks: list[Document] = []
        for section_path, group in groupby(paragraphs, key=lambda p: p[1]):
            section_paras = [p[0] for p in group]
            heading = " > ".join(section_path) if section_path else "未识别章节"
            prefix = f"章节：{heading}\n\n"
            if len(prefix) < self.chunk_size:
                injected = prefix
                body_size = self.chunk_size - len(prefix)
            else:
                injected = ""
                body_size = self.chunk_size
            body_overlap = min(self.overlap, max(0, body_size - 1))
            pieces = self._split_text("\n\n".join(section_paras), body_size, body_overlap)
            for piece in pieces:
                chunks.append(
                    Document(
                        text=injected + piece,
                        metadata={
                            **doc.metadata,
                            "chunk_strategy": "structure",
                            "heading": heading,
                            "section_path": heading,  # Chroma metadata must be flat scalars
                            "heading_injected": bool(injected),
                        },
                    )
                )
        return chunks

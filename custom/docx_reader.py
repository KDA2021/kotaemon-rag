# -*- coding: utf-8 -*-
"""custom docx reader: paragraphs + tables (merged cells, row-wise join) -> kotaemon Document.

Interface aligned with kotaemon loaders (HtmlReader/PyMuPDFReader):
    load_data(file_path, extra_info=None, **kwargs) -> list[Document]
Registered in flowsettings.py by replacing KH_DEFAULT_FILE_EXTRACTORS[".docx"].
"""
from pathlib import Path
from typing import Optional

from llama_index.core.readers.base import BaseReader

from kotaemon.base import Document


class DocxReader(BaseReader):
    """Read .docx with python-docx: body paragraphs and tables in document order.

    - Each non-empty paragraph becomes a text block.
    - Each table row is joined cell-wise with " | " (merged cells appear once per
      logical cell; rows of vertically merged cells repeat the value, acceptable).
    - Output is a single Document per file; downstream splitter does chunking.
    """

    def __init__(self, *args, **kwargs):
        try:
            import docx  # noqa: F401
        except ImportError:
            raise ImportError(
                "python-docx is not installed. "
                "Install with: pip install python-docx"
            )
        super().__init__()

    def load_data(
        self, file_path: Path | str, extra_info: Optional[dict] = None, **kwargs
    ) -> list[Document]:
        from docx import Document as DocxDocument
        from docx.table import Table
        from docx.text.paragraph import Paragraph

        file_path = Path(file_path).resolve()
        doc = DocxDocument(str(file_path))
        blocks: list[str] = []

        for child in doc.element.body.iterchildren():
            tag = child.tag
            if tag.endswith("}p"):
                text = Paragraph(child, doc).text.strip()
                if text:
                    blocks.append(text)
            elif tag.endswith("}tbl"):
                table = Table(child, doc)
                rows: list[str] = []
                for row in table.rows:
                    cells: list[str] = []
                    seen: set[int] = set()
                    for cell in row.cells:
                        # merged cells repeat across the span; keep the logical cell once
                        key = id(cell._tc)
                        if key in seen:
                            continue
                        seen.add(key)
                        cells.append(cell.text.strip().replace("\n", " "))
                    rows.append(" | ".join(cells))
                if rows:
                    blocks.append("\n".join(rows))

        text = "\n\n".join(blocks)
        extra_info = extra_info or {}
        return [
            Document(
                text=text,
                metadata={"page_label": 1, **extra_info},
            )
        ]

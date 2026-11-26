# -*- coding: utf-8 -*-
"""custom ONNX cross-encoder reranker (no torch): bge-reranker-base int8.

Interface aligned with kotaemon BaseReranking / CohereReranking:
    run(documents: list[Document], query: str) -> list[Document]
Reorders documents by query-doc relevance and sets metadata["reranking_score"].
"""
from pathlib import Path

from kotaemon.base import Document
from kotaemon.rerankings.base import BaseReranking


class ONNXReranking(BaseReranking):
    model_dir: str = ""
    model_file: str = "model_int8.onnx"
    max_length: int = 512
    batch_size: int = 16

    def _load(self):
        if getattr(self, "_session", None) is None:
            import onnxruntime as ort
            from tokenizers import Tokenizer

            path = Path(self.model_dir)
            self._session = ort.InferenceSession(
                str(path / self.model_file), providers=["CPUExecutionProvider"]
            )
            self._tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
            try:
                self._pad_id = self._tokenizer.token_to_id("[PAD]") or 0
            except Exception:  # noqa: BLE001
                self._pad_id = 0
            try:
                self._unk_id = self._tokenizer.token_to_id("<unk>") or 0
            except Exception:  # noqa: BLE001
                self._unk_id = 0
        return self._session, self._tokenizer

    def run(self, documents: list[Document], query: str) -> list[Document]:
        if not documents:
            return documents
        session, tokenizer = self._load()
        scores: list[float] = []
        for i in range(0, len(documents), self.batch_size):
            batch = documents[i : i + self.batch_size]
            encs = [tokenizer.encode(query, d.content) for d in batch]
            for enc in encs:
                enc.truncate(self.max_length, direction="right")
            max_len = max(len(enc.ids) for enc in encs)
            ids, masks = [], []
            for enc in encs:
                raw = [x if x is not None else (self._unk_id or 0) for x in enc.ids]
                pad = max_len - len(raw)
                ids.append(raw + [self._pad_id] * pad)
                masks.append([1] * len(raw) + [0] * pad)
            import numpy as np

            logits = session.run(
                None,
                {
                    "input_ids": np.array(ids, dtype=np.int64),
                    "attention_mask": np.array(masks, dtype=np.int64),
                },
            )[0]
            scores.extend(1.0 / (1.0 + np.exp(-logits[:, 0].astype(float))))
        for doc, s in zip(documents, scores):
            doc.metadata["reranking_score"] = float(s)
        order = sorted(range(len(documents)), key=lambda idx: -scores[idx])
        return [documents[idx] for idx in order]

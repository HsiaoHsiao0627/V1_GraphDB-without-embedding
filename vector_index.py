# -*- coding: utf-8 -*-
"""
vector_index.py
------------------
把知識圖譜中每個節點轉成一段可讀文字（node text representation），
再建立語意向量索引，用於 GraphRAG 的「向量檢索」端。

Demo 版本使用 TF-IDF（scikit-learn）+ jieba 中文斷詞，
好處是完全離線、不需下載大型 embedding 模型即可在此環境運行。

正式環境建議：
    - 將 TfidfVectorSearch 替換為呼叫嵌入模型 API（例如 Voyage AI 的
      voyage-3 系列，Anthropic 官方推薦的 embedding 供應商），
      或改用 Neo4j 原生的 vector index（Neo4j 5.x 支援 CREATE VECTOR INDEX）。
    - 介面 (build / search) 維持不變，上層 retriever.py 不需修改。
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import jieba
import networkx as nx
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)


def node_to_text(node_id: str, attrs: dict) -> str:
    """把節點屬性攤平成一段自然語言描述，作為向量化與 LLM context 的來源。"""
    label = attrs.get("label", "")
    parts = [f"[{label}]"]
    for k, v in attrs.items():
        if k == "label" or v is None:
            continue
        parts.append(f"{k}={v}")
    return " ".join(parts)


def _tokenize_zh(text: str) -> str:
    """jieba 斷詞後以空白重組，供 TfidfVectorizer 使用（避免整段中文被當成單一 token）。"""
    return " ".join(jieba.cut(text))


@dataclass
class VectorIndex:
    node_ids: list[str] = field(default_factory=list)
    node_texts: list[str] = field(default_factory=list)
    vectorizer: TfidfVectorizer | None = None
    matrix = None  # scipy sparse matrix

    def build(self, g: nx.MultiDiGraph) -> "VectorIndex":
        self.node_ids = list(g.nodes())
        self.node_texts = [node_to_text(nid, g.nodes[nid]) for nid in self.node_ids]
        tokenized = [_tokenize_zh(t) for t in self.node_texts]

        self.vectorizer = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b")
        self.matrix = self.vectorizer.fit_transform(tokenized)
        logger.info("向量索引建立完成: %d 個節點, %d 維特徵", len(self.node_ids), self.matrix.shape[1])
        return self

    def search(self, query: str, top_k: int = 8) -> list[tuple[str, float]]:
        """回傳 [(node_id, similarity_score), ...]，依相似度由高到低排序。"""
        if self.vectorizer is None:
            raise RuntimeError("VectorIndex 尚未 build()")
        q_vec = self.vectorizer.transform([_tokenize_zh(query)])
        sims = cosine_similarity(q_vec, self.matrix).flatten()
        top_idx = np.argsort(-sims)[:top_k]
        return [(self.node_ids[i], float(sims[i])) for i in top_idx if sims[i] > 0]


if __name__ == "__main__":
    from pathlib import Path

    from data_loader import load_dataset
    from graph_builder import build_networkx_graph

    ds = load_dataset(Path(__file__).parent / "data")
    g = build_networkx_graph(ds)
    idx = VectorIndex().build(g)

    for q in ["馬偕醫院淡水分院", "肇責比例100%的案件", "失能等級"]:
        print(f"\n查詢: {q}")
        for nid, score in idx.search(q, top_k=5):
            print(f"  {score:.3f}  {nid}")

# -*- coding: utf-8 -*-
"""
retriever.py
--------------
混合式 GraphRAG 檢索器（Hybrid Graph + Vector Retriever）。

流程：
    1. 向量檢索：用 query 對 VectorIndex 做語意相似度搜尋，取得 seed nodes
       （例如問「馬偕醫院淡水分院」會先命中該 Hospital 節點）
    2. 圖譜擴展：以 seed nodes 為起點，在知識圖譜上做 k-hop 鄰居擴展，
       把相關的 Case / Victim / ClaimItem / Payment 等節點一併納入
       （這一步是純向量 RAG 做不到的 —— 能沿著關係把「同一案件的
       所有理賠項目、就醫紀錄、給付金額」一次串起來）
    3. 子圖轉文字：把擴展後的子圖轉成結構化文字 context，交給 LLM 生成答案

這個設計對應保險理賠場景常見的問題型態，例如：
    「李*喜這個案件的核定金額總共多少？」-> 需要 Victim -> ClaimItem 的彙總
    「馬偕醫院淡水分院處理過哪些案件？」   -> 需要從 Hospital 反查 Victim -> Case
    「哪些案件本車肇責比例是100%？」       -> 純結構化查詢，走 Case 節點屬性過濾即可
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import networkx as nx

from vector_index import VectorIndex, node_to_text

logger = logging.getLogger(__name__)


@dataclass
class RetrievedContext:
    seed_nodes: list[str]
    subgraph_nodes: list[str]
    context_text: str


@dataclass
class GraphRAGRetriever:
    graph: nx.MultiDiGraph
    vector_index: VectorIndex
    top_k_seed: int = 5
    hop: int = 2
    max_context_nodes: int = 40

    def _expand_khop(self, seed_nodes: list[str]) -> set[str]:
        """對每個 seed node 做 k-hop 鄰居擴展（不分方向，因為關係語意雙向都有意義）。"""
        undirected = self.graph.to_undirected(as_view=True)
        expanded: set[str] = set(seed_nodes)
        frontier = set(seed_nodes)
        for _ in range(self.hop):
            next_frontier = set()
            for n in frontier:
                if n in undirected:
                    next_frontier.update(undirected.neighbors(n))
            frontier = next_frontier - expanded
            expanded.update(next_frontier)
        return expanded

    def _subgraph_to_text(self, nodes: set[str]) -> str:
        """把子圖節點與彼此之間的邊，轉成結構化、LLM 容易讀的文字 context。"""
        nodes = list(nodes)[: self.max_context_nodes]
        node_set = set(nodes)
        lines = ["=== 相關節點 ==="]
        for nid in nodes:
            attrs = self.graph.nodes[nid]
            lines.append(f"- {node_to_text(nid, attrs)}")

        lines.append("\n=== 節點之間的關係 ===")
        seen_edges = set()
        for u, v, attrs in self.graph.edges(data=True):
            if u in node_set and v in node_set:
                rel = attrs.get("label", "RELATED_TO")
                edge_key = (u, rel, v)
                if edge_key in seen_edges:
                    continue
                seen_edges.add(edge_key)
                extra = {k: val for k, val in attrs.items() if k != "label" and val is not None}
                extra_str = f" ({extra})" if extra else ""
                lines.append(f"- {u} -[{rel}]-> {v}{extra_str}")

        return "\n".join(lines)

    def retrieve(self, query: str) -> RetrievedContext:
        seed_hits = self.vector_index.search(query, top_k=self.top_k_seed)
        seed_nodes = [nid for nid, _score in seed_hits]

        if not seed_nodes:
            logger.warning("向量檢索沒有命中任何節點，query=%r", query)
            return RetrievedContext(seed_nodes=[], subgraph_nodes=[], context_text="(找不到相關資料)")

        subgraph_nodes = self._expand_khop(seed_nodes)
        context_text = self._subgraph_to_text(subgraph_nodes)

        logger.info(
            "檢索完成: query=%r, seed=%d, 擴展後子圖節點=%d",
            query,
            len(seed_nodes),
            len(subgraph_nodes),
        )
        return RetrievedContext(
            seed_nodes=seed_nodes,
            subgraph_nodes=list(subgraph_nodes),
            context_text=context_text,
        )


if __name__ == "__main__":
    from pathlib import Path

    from data_loader import load_dataset
    from graph_builder import build_networkx_graph

    ds = load_dataset(Path(__file__).parent / "data")
    g = build_networkx_graph(ds)
    idx = VectorIndex().build(g)
    retriever = GraphRAGRetriever(graph=g, vector_index=idx, hop=2)

    ctx = retriever.retrieve("李*喜這個案件的醫療理賠核定金額總共是多少？")
    print(ctx.context_text)

# -*- coding: utf-8 -*-
"""
graph_builder.py
------------------
把 InsuranceDataset 轉成知識圖譜。

節點 (Node) 類型
    Case          案件（任意險賠案號碼）
    Policy        保單（任意險 / 強制險保單號碼）
    Insured       被保險人
    Victim        受害人（姓名隱碼 + 證件號碼隱碼 組成唯一鍵）
    ClaimItem     受害人理賠請求項目（一筆損失項目）
    Hospital      醫院
    Doctor        醫師
    CoverageType  第三人責任險承保險種
    Payment       實際理賠給付紀錄

關係 (Edge) 類型
    (Case)-[:UNDER_POLICY]->(Policy)
    (Case)-[:LINKED_CTPL_CASE]->(Case)              強制險關聯賠案
    (Case)-[:HAS_INSURED]->(Insured)
    (Case)-[:HAS_VICTIM]->(Victim)
    (Victim)-[:CLAIMED]->(ClaimItem)
    (Victim)-[:TREATED_AT]->(Hospital)
    (Victim)-[:TREATED_BY]->(Doctor)
    (Policy)-[:COVERS]->(CoverageType)               承保資訊（保額為邊屬性）
    (Case)-[:PAID]->(Payment)
    (Payment)-[:OF_TYPE]->(CoverageType)

本模組提供兩種輸出：
    1. build_networkx_graph()  -> 回傳 networkx.MultiDiGraph，可直接用於本機 Demo / 檢索
    2. export_cypher()         -> 輸出可直接貼到 Neo4j Browser / cypher-shell 執行的建圖腳本，
                                   用於正式環境部署（MERGE 避免重複建立節點）
"""
from __future__ import annotations

import logging
from pathlib import Path

import networkx as nx
import pandas as pd

from data_loader import InsuranceDataset, load_dataset

logger = logging.getLogger(__name__)


def _node_id(prefix: str, *parts: str) -> str:
    """產生穩定、可讀的節點 ID，例如 Case:0101V2411044"""
    clean = "|".join(str(p) for p in parts if p is not None)
    return f"{prefix}:{clean}"


def build_networkx_graph(ds: InsuranceDataset) -> nx.MultiDiGraph:
    g = nx.MultiDiGraph()

    # ---------- 1. 案件 Case + 保單 Policy + 被保險人 Insured ----------
    for _, row in ds.cases.iterrows():
        case_no = row["任意險賠案號碼"]
        case_id = _node_id("Case", case_no)
        g.add_node(
            case_id,
            label="Case",
            case_no=case_no,
            accident_date=row.get("事故日期"),
            accident_area=row.get("事故地區"),
            cause=row.get("出險原因"),
            fault_code=row.get("肇責代碼"),
            own_fault_pct=row.get("本車肇責比例"),
            other_fault_pct=row.get("對方車肇責比例"),
            third_fault_pct=row.get("其他肇責比例(非車輛)"),
        )

        policy_id = _node_id("Policy", row.get("任意險保單號碼"))
        g.add_node(policy_id, label="Policy", policy_no=row.get("任意險保單號碼"), policy_type="任意險")
        g.add_edge(case_id, policy_id, label="UNDER_POLICY")

        if row.get("強制險保單號碼"):
            ctpl_policy_id = _node_id("Policy", row.get("強制險保單號碼"))
            g.add_node(ctpl_policy_id, label="Policy", policy_no=row.get("強制險保單號碼"), policy_type="強制險")
            if row.get("關聯之強制險賠案號碼"):
                ctpl_case_id = _node_id("Case", row.get("關聯之強制險賠案號碼"))
                g.add_node(ctpl_case_id, label="Case", case_no=row.get("關聯之強制險賠案號碼"), case_type="強制險")
                g.add_edge(ctpl_case_id, ctpl_policy_id, label="UNDER_POLICY")
                g.add_edge(case_id, ctpl_case_id, label="LINKED_CTPL_CASE")

        if row.get("被保險人"):
            insured_id = _node_id("Insured", row.get("被保險人"))
            g.add_node(insured_id, label="Insured", name=row.get("被保險人"))
            g.add_edge(case_id, insured_id, label="HAS_INSURED")

    # ---------- 2. 受害人 Victim + 理賠請求項目 ClaimItem ----------
    for _, row in ds.victim_claims.iterrows():
        case_id = _node_id("Case", row.get(  "任意險賠案號碼"))
        victim_key = (row.get("受害人姓名(隱碼)"), row.get("證件號碼(隱碼)"), row.get("case_seq_key"))
        victim_id = _node_id("Victim", *victim_key)
        g.add_node(
            victim_id,
            label="Victim",
            name=row.get("受害人姓名(隱碼)"),
            gender=row.get("性別"),
            age=row.get("年齡"),
            injury_type=row.get("受傷類型(醫療/失能/死亡)"),
            disability_level=row.get("失能等級"),
        )
        g.add_edge(case_id, victim_id, label="HAS_VICTIM")

        if row.get("損失項目(多筆)"):
            item_id = _node_id(
                "ClaimItem", row.get("case_seq_key"), row.get("損失項目(多筆)"), str(row.name)
            )
            g.add_node(
                item_id,
                label="ClaimItem",
                item_name=row.get("損失項目(多筆)"),
                amount=row.get("核定金額(多筆)"),
            )
            g.add_edge(victim_id, item_id, label="CLAIMED")

    # ---------- 3. 就醫紀錄：醫院 Hospital + 醫師 Doctor ----------
    for _, row in ds.victim_medical.iterrows():
        victim_key = (row.get("受害人姓名(隱碼)"), row.get("證件號碼(隱碼)"), row.get("case_seq_key"))
        victim_id = _node_id("Victim", *victim_key)
        # 若同一受害人在請求明細已建立節點則沿用，否則補建
        if victim_id not in g:
            g.add_node(
                victim_id,
                label="Victim",
                name=row.get("受害人姓名(隱碼)"),
                gender=row.get("性別"),
                age=row.get("年齡"),
                injury_type=row.get("受傷類型(醫療/失能/死亡)"),
                disability_level=row.get("失能等級"),
            )
            case_id = _node_id("Case", row.get("任意險賠案號碼"))
            g.add_edge(case_id, victim_id, label="HAS_VICTIM")

        if row.get("醫院代碼、名稱(多筆)"):
            hospital_id = _node_id("Hospital", row.get("醫院代碼、名稱(多筆)"))
            g.add_node(hospital_id, label="Hospital", name=row.get("醫院代碼、名稱(多筆)"))
            g.add_edge(
                victim_id,
                hospital_id,
                label="TREATED_AT",
                visit_type=row.get("住院或門診"),
                inpatient_days=row.get("住院天數(含加護病房)"),
            )

        if row.get("醫師姓名(多筆)"):
            doctor_id = _node_id("Doctor", row.get("醫師姓名(多筆)"))
            g.add_node(doctor_id, label="Doctor", name=row.get("醫師姓名(多筆)"))
            g.add_edge(victim_id, doctor_id, label="TREATED_BY")

    # ---------- 4. 承保資訊 Coverage ----------
    for _, row in ds.coverage.iterrows():
        policy_id = _node_id("Policy", row.get("任意險保單號碼"))
        if policy_id not in g:
            g.add_node(policy_id, label="Policy", policy_no=row.get("任意險保單號碼"), policy_type="任意險")
        if row.get("第三人責任險險種(多筆)"):
            coverage_id = _node_id("CoverageType", row.get("第三人責任險險種(多筆)"))
            g.add_node(coverage_id, label="CoverageType", name=row.get("第三人責任險險種(多筆)"))
            g.add_edge(policy_id, coverage_id, label="COVERS", insured_amount=row.get("保險金額(多筆)"))

    # ---------- 5. 理賠給付 Payment ----------
    for idx, row in ds.payments.iterrows():
        case_id = _node_id("Case", row.get("任意險賠案號碼"))
        payment_id = _node_id("Payment", row.get("case_seq_key"), str(idx))
        g.add_node(
            payment_id,
            label="Payment",
            coverage_name=row.get("任意險付險種(多筆)"),
            amount=row.get("任意險賠付金額"),
            pay_date=row.get("任意險賠付日期"),
            ctpl_amount=row.get("強制險賠付金額"),
        )
        g.add_edge(case_id, payment_id, label="PAID")
        if row.get("任意險付險種(多筆)"):
            # 付險種字串常帶有商品代碼後綴，例如 "31-...(傷害)-自用_VA5031_1"，取主名稱對應到 CoverageType
            coverage_name = row.get("任意險付險種(多筆)").split("_")[0]
            coverage_id = _node_id("CoverageType", coverage_name)
            if coverage_id in g:
                g.add_edge(payment_id, coverage_id, label="OF_TYPE")

    logger.info("圖譜建立完成: %d 個節點, %d 條邊", g.number_of_nodes(), g.number_of_edges())
    return g


# ------------------------------------------------------------------
# Neo4j Cypher 匯出（正式環境部署用）
# ------------------------------------------------------------------
def _escape(v) -> str:
    if v is None:
        return "null"
    v = str(v).replace("\\", "\\\\").replace("'", "\\'")
    return f"'{v}'"


def export_cypher(g: nx.MultiDiGraph, out_path: str | Path) -> None:
    """把 networkx 圖轉成 Cypher MERGE 語句，供 Neo4j 匯入使用。"""
    lines = [
        "// 由 graph_builder.export_cypher() 自動產生",
        "// 建議先建立唯一性約束以加速 MERGE 並避免重複節點",
        "CREATE CONSTRAINT IF NOT EXISTS FOR (c:Case) REQUIRE c.id IS UNIQUE;",
        "CREATE CONSTRAINT IF NOT EXISTS FOR (p:Policy) REQUIRE p.id IS UNIQUE;",
        "CREATE CONSTRAINT IF NOT EXISTS FOR (v:Victim) REQUIRE v.id IS UNIQUE;",
        "",
    ]

    for node_id, attrs in g.nodes(data=True):
        label = attrs.get("label", "Entity")
        props = {k: v for k, v in attrs.items() if k != "label" and v is not None}
        props["id"] = node_id
        prop_str = ", ".join(f"{k}: {_escape(v)}" for k, v in props.items())
        lines.append(f"MERGE (n:{label} {{id: {_escape(node_id)}}}) SET n += {{{prop_str}}};")

    lines.append("")
    for u, v, attrs in g.edges(data=True):
        rel = attrs.get("label", "RELATED_TO")
        edge_props = {k: val for k, val in attrs.items() if k != "label" and val is not None}
        prop_str = (
            " {" + ", ".join(f"{k}: {_escape(val)}" for k, val in edge_props.items()) + "}"
            if edge_props
            else ""
        )
        lines.append(
            f"MATCH (a {{id: {_escape(u)}}}), (b {{id: {_escape(v)}}}) "
            f"MERGE (a)-[:{rel}{prop_str}]->(b);"
        )

    Path(out_path).write_text("\n".join(lines), encoding="utf-8")
    logger.info("Cypher 腳本已輸出: %s (%d 行)", out_path, len(lines))


if __name__ == "__main__":
    ds = load_dataset(Path(__file__).parent / "data")
    g = build_networkx_graph(ds)
    print(f"節點數: {g.number_of_nodes()}, 邊數: {g.number_of_edges()}")

    # 印出各類節點數量統計
    from collections import Counter

    label_counts = Counter(attrs.get("label") for _, attrs in g.nodes(data=True))
    for label, cnt in label_counts.items():
        print(f"  {label}: {cnt}")

    export_cypher(g, Path(__file__).parent / "graph_export.cypher")

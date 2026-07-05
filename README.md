# 保險理賠資料 Graph RAG 架構

以附件五份 CSV（案件主檔、受害人請求明細、受害人醫療明細、承保資訊、理賠資訊）為資料源，
建構「知識圖譜 + 向量索引」的混合式 Graph RAG 系統。

## 為什麼這批資料適合 Graph RAG，而不是純向量 RAG

這五份 CSV 本質上是**高度關聯式**的結構化資料：一個案件（Case）底下有多個受害人
（Victim），每個受害人有多筆理賠請求項目（ClaimItem）與多筆就醫紀錄
（Hospital / Doctor），案件又對應到保單（Policy）、承保險種（CoverageType）與
實際給付紀錄（Payment）。

純向量 RAG（把每一列 CSV 轉成一段文字去做相似度檢索）在回答「這個案件的理賠項目
總共多少」這類需要**跨資料表彙總、多跳關聯**的問題時效果很差，因為向量相似度找到的
是「語意相近」的段落，而不是「結構上相關」的段落。Graph RAG 用知識圖譜把這些關聯顯式
建模成節點與邊，檢索時可以做 k-hop 圖遍歷，把同一案件下所有相關記錄一次撈出來，
再交給 LLM 生成答案。

## 架構總覽

```
CSV 資料來源 (5 檔)
        │
        ▼
資料清理與實體萃取 (data_loader.py)
   - 處理不一致編碼 (UTF-16 / Big5 / UTF-8)
   - 建立跨檔案合併鍵 case_seq_key (賠案號碼+結次號+保單號碼)
        │
        ├──────────────┐
        ▼              ▼
知識圖譜建構        向量索引建構
(graph_builder.py) (vector_index.py)
   - NetworkX graph     - 節點屬性 -> 自然語言描述
   - 節點/關係 schema    - jieba 斷詞 + TF-IDF 向量化
   - 可匯出 Cypher      - (正式環境可換 Voyage AI embedding
     供 Neo4j 部署        或 Neo4j native vector index)
        │              │
        └──────┬───────┘
               ▼
        混合式檢索器 (retriever.py)
   - Step 1: 向量檢索找 seed nodes
   - Step 2: 以 seed nodes 做 k-hop 圖擴展
   - Step 3: 子圖轉結構化文字 context
               │
               ▼
        LLM 生成回答 (rag_pipeline.py)
   - 組 system prompt + context + question
   - 呼叫 Claude API (claude-sonnet-4-6)
```

## 知識圖譜 Schema

**節點 (Node Label)**

| Label | 說明 | 來源檔案 |
|---|---|---|
| `Case` | 案件（任意險賠案號碼，含關聯之強制險賠案） | 五筆測試資料 |
| `Policy` | 保單（任意險 / 強制險） | 五筆測試資料、承保資訊 |
| `Insured` | 被保險人 | 五筆測試資料 |
| `Victim` | 受害人（姓名隱碼+證件隱碼+結次唯一識別） | 受害人請求明細、受害人醫療明細 |
| `ClaimItem` | 受害人單筆理賠請求項目與核定金額 | 受害人請求明細 |
| `Hospital` | 就醫醫院 | 受害人醫療明細 |
| `Doctor` | 診治醫師 | 受害人醫療明細 |
| `CoverageType` | 第三人責任險承保險種 | 承保資訊、理賠資訊 |
| `Payment` | 實際理賠給付紀錄（任意險+強制險金額） | 理賠資訊 |

**關係 (Relationship)**

```
(Case)-[:UNDER_POLICY]->(Policy)
(Case)-[:LINKED_CTPL_CASE]->(Case)        // 任意險案件連結強制險案件
(Case)-[:HAS_INSURED]->(Insured)
(Case)-[:HAS_VICTIM]->(Victim)
(Victim)-[:CLAIMED]->(ClaimItem)
(Victim)-[:TREATED_AT]->(Hospital)        // 邊屬性: visit_type, inpatient_days
(Victim)-[:TREATED_BY]->(Doctor)
(Policy)-[:COVERS]->(CoverageType)        // 邊屬性: insured_amount
(Case)-[:PAID]->(Payment)
(Payment)-[:OF_TYPE]->(CoverageType)
```

## 檔案結構

```
graph_rag/
├── data/                  # 原始 CSV（請放入五份附件檔案，檔名需與原始一致）
├── data_loader.py         # 讀檔、清理編碼、建立合併鍵
├── graph_builder.py       # 建 NetworkX 圖譜 + 匯出 Neo4j Cypher
├── vector_index.py        # 節點文字化 + TF-IDF 向量索引
├── retriever.py           # 混合式檢索（向量找種子 + 圖譜k-hop擴展）
├── rag_pipeline.py        # 整合檢索與 Claude API 生成回答
├── requirements.txt
└── README.md
```

## 快速開始

```bash
pip install -r requirements.txt

# 1. 單獨測試各模組
python3 data_loader.py       # 檢查資料是否正確讀取
python3 graph_builder.py     # 建圖並輸出 graph_export.cypher
python3 vector_index.py      # 測試向量檢索
python3 retriever.py         # 測試混合式檢索（不需 API key）

# 2. 完整 RAG 問答（需要 Claude API key）
export ANTHROPIC_API_KEY=sk-ant-xxxx
python3 rag_pipeline.py
```

若未設定 `ANTHROPIC_API_KEY`，`rag_pipeline.py` 會 fallback 直接印出檢索到的
子圖 context，方便你在導入 LLM 前先驗證檢索品質。

## 部署到正式 Neo4j 環境

`graph_builder.py` 的 `export_cypher()` 會把 NetworkX 圖轉成含 `MERGE` 語句的
`.cypher` 檔，可直接貼到 Neo4j Browser 或用 `cypher-shell < graph_export.cypher`
匯入。正式環境建議：

1. 用 Neo4j 5.x 的 native vector index（`CREATE VECTOR INDEX`）取代 demo 中的
   TF-IDF，並改用真正的 embedding 模型（例如 Voyage AI）產生節點向量。
2. 若資料量成長，`Case`/`Policy`/`Victim` 節點建議加上唯一性約束
   （腳本已內建 `CREATE CONSTRAINT`），避免重複匯入造成節點膨脹。
3. 檢索器（`retriever.py`）的邏輯可直接改寫成 Cypher 查詢
   （`CALL db.index.vector.queryNodes(...)` 找種子節點，再用
   `MATCH (n)-[*1..2]-(m)` 做 k-hop 擴展），取代目前 NetworkX 版本。

## 已知資料限制

- `五筆測試資料.csv`（案件主檔）沒有「任意險結次號」欄位，因此案件層級的合併鍵僅用
  賠案號碼+保單號碼；其餘四份檔案則以賠案號碼+結次號+保單號碼作為結次層級的合併鍵。
- 受害人姓名/證件號碼為隱碼（如 `李*喜`、`F1*****055`），無法唯一識別真實個人，
  本架構以「姓名隱碼+證件隱碼+所屬結次」組合鍵近似識別同一受害人，正式環境應改用
  未隱碼的內部受害人ID。
- Demo 向量索引使用 TF-IDF，僅適合小量資料驗證流程；筆數增加後應換成真正的語意
  embedding 模型以提升召回品質。

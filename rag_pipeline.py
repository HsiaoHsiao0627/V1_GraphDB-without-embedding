# -*- coding: utf-8 -*-
"""
rag_pipeline.py
------------------
GraphRAG 端到端主流程：
    使用者問題 -> GraphRAGRetriever 取得子圖 context -> 組 Prompt -> 呼叫 Claude API 生成答案

需要環境變數 ANTHROPIC_API_KEY 才能實際呼叫 LLM；
若未設定，會 fallback 只印出檢索到的 context（方便先驗證檢索品質）。
"""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

# Windows 的 PowerShell 預設主控台編碼常常不是 UTF-8，會導致中文輸出變成空白或亂碼
# 且不一定會拋出例外。這裡強制把 stdout/stderr 轉成 UTF-8，確保中文能正常印出。
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass

from data_loader import load_dataset
from graph_builder import build_networkx_graph
from retriever import GraphRAGRetriever, RetrievedContext
from vector_index import VectorIndex

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """你是一個保險理賠資料助理。你會收到從知識圖譜中檢索出來的結構化資料
（節點代表案件、保單、被保險人、受害人、理賠項目、醫院、醫師、承保險種、給付紀錄，
邊代表它們之間的關係），請只根據提供的資料回答問題。

規則：
1. 只使用 context 中出現的資料作答，不要憑空推測或杜撰數字。
2. 若 context 不足以回答問題，明確說明缺少哪些資訊。
3. 涉及金額加總時，逐項列出後再給總和，方便使用者核對。
4. 用繁體中文回答，語氣專業精簡。
"""


class GraphRAGPipeline:
    def __init__(
        self,
        data_dir: str | Path,
        hop: int = 2,
        top_k_seed: int = 5,
        llm_backend: str = "claude",
        ollama_model: str = "qwen3.5:4b",
        ollama_host: str = "http://localhost:11434",
        ollama_timeout: int = 1200,
    ):
        """
        llm_backend: "claude" (呼叫 Anthropic API) 或 "ollama" (呼叫本機 Ollama 服務)
        ollama_model: 本機已用 `ollama pull` 下載好的模型標籤，例如 qwen3.5:4b, qwen3.5:9b
        ollama_host: Ollama 服務位址，預設本機 11434 埠，不需更改
        """
        ds = load_dataset(data_dir)
        self.graph = build_networkx_graph(ds)
        self.vector_index = VectorIndex().build(self.graph)
        self.retriever = GraphRAGRetriever(
            graph=self.graph,
            vector_index=self.vector_index,
            hop=hop,
            top_k_seed=top_k_seed,
        )
        self.llm_backend = llm_backend
        self.ollama_model = ollama_model
        self.ollama_host = ollama_host
        self.ollama_timeout = ollama_timeout

    def _build_prompt(self, question: str, ctx: RetrievedContext) -> str:
        return (
            f"以下是從知識圖譜檢索到的相關資料：\n\n{ctx.context_text}\n\n"
            f"使用者問題：{question}\n\n請根據以上資料回答。"
        )

    def _call_claude(self, prompt: str) -> str:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("未設定 ANTHROPIC_API_KEY 環境變數")

        import anthropic

        client = anthropic.Anthropic(api_key=api_key)
        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=1024,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(block.text for block in response.content if block.type == "text")

    def _call_ollama(self, prompt: str) -> str:
        """呼叫本機 Ollama 服務（例如跑 Qwen3.5），需先 `ollama pull <model>` 並保持
        `ollama serve`（安裝完成後通常會自動在背景常駐）。

        CPU 推論本身較慢，若模型剛啟動（尚未載入記憶體）第一次呼叫可能要等
        1-2 分鐘以上；context 越長（圖譜擴展節點越多）也會拉長生成時間，
        因此預設把 timeout 拉到 1200 秒（20 分鐘）。若持續逾時，建議：
          1. 先用 `ollama run <model>` 手動跑一次讓模型留在記憶體中暖機
          2. 降低 GraphRAGRetriever 的 hop / top_k_seed 縮短 context
          3. 換用更小的模型（例如 qwen3.5:2b 或 qwen3.5:0.8b）
        """
        import requests

        print(f"  [正在呼叫本機模型 {self.ollama_model}，CPU 推論可能需要數十秒到數分鐘，請耐心等候...]")

        try:
            resp = requests.post(
                f"{self.ollama_host}/api/chat",
                json={
                    "model": self.ollama_model,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    "stream": False,
                    # Qwen3.5 屬於「思考型」模型，預設會把推理過程塞進 thinking 欄位，
                    # 常常思考到 token 用完卻沒真正輸出最終答案（content 為空）。
                    # 關閉 think 讓模型直接生成答案，速度也會快很多。
                    "think": False,
                    "options": {"num_predict": 800},
                },
                timeout=self.ollama_timeout,
            )
            resp.raise_for_status()
        except requests.exceptions.ConnectionError as e:
            raise RuntimeError(
                f"無法連線到 Ollama ({self.ollama_host})，"
                "請確認已安裝 Ollama 且服務正在執行（可先跑 `ollama run "
                f"{self.ollama_model}` 測試）。"
            ) from e
        except requests.exceptions.ReadTimeout as e:
            raise RuntimeError(
                f"呼叫本機模型逾時（已等待 {self.ollama_timeout} 秒）。"
                "CPU 推論搭配較長 context 可能真的需要很久，"
                "建議先用 `ollama run "
                f"{self.ollama_model}` 手動暖機，或改用更小的模型 / 縮短 context。"
            ) from e

        data = resp.json()
        content = data.get("message", {}).get("content", "").strip()
        if not content:
            # 極少數情況下即使關閉 think，模型仍把內容留在 thinking 欄位，
            # 這裡 fallback 取用 thinking 內容並標註來源，避免整段浪費掉。
            thinking = data.get("message", {}).get("thinking", "").strip()
            if thinking:
                return f"[注意：模型未產生正式 content，以下為其思考過程末段，僅供參考]\n...{thinking[-1500:]}"
            raise RuntimeError(f"本機模型回傳了空白內容，原始回應: {data}")
        return content

    def answer(self, question: str) -> str:
        ctx = self.retriever.retrieve(question)
        prompt = self._build_prompt(question, ctx)

        if self.llm_backend == "ollama":
            try:
                return self._call_ollama(prompt)
            except RuntimeError as e:
                logger.warning("%s；僅回傳檢索到的 context。", e)
                return f"[未成功呼叫本機模型，以下為檢索到的原始 context]\n\n{ctx.context_text}"

        try:
            return self._call_claude(prompt)
        except RuntimeError as e:
            logger.warning("%s；僅回傳檢索到的 context。", e)
            return f"[未呼叫 LLM，以下為檢索到的原始 context]\n\n{ctx.context_text}"


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    # 切換後端：llm_backend="claude" 呼叫 Anthropic API，
    # llm_backend="ollama" 呼叫本機 Ollama（例如 Qwen3.5），需先 `ollama pull qwen3.5:4b`
    # top_k_seed / hop 調小可縮短 context，加快 CPU 推論速度（但檢索到的相關資訊也會變少）
    pipeline = GraphRAGPipeline(
        data_dir=Path(__file__).parent / "data",
        llm_backend="ollama",
        ollama_model="qwen3.5:4b",
        top_k_seed=3,
        hop=1,
    )

    demo_questions = [
        "李*喜這個案件的所有理賠項目與核定金額分別是多少？總計多少？",
        "馬偕醫院淡水分院處理過哪些受害人的就醫紀錄？",
        "本車肇責比例100%的案件有哪些？",
    ]

    for q in demo_questions:
        print("=" * 80)
        print("Q:", q)
        print("-" * 80)
        print(pipeline.answer(q))
        print()

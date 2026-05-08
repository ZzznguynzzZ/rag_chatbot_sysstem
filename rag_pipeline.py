"""
=============================================================
Module 3: LLMGenerator + RAGPipeline + RAGEvaluator
=============================================================
Chức năng:
  - LLMGenerator  : Gọi LLM (Anthropic/OpenAI/Ollama) để sinh câu trả lời
  - RAGPipeline   : Orchestrator kết nối toàn bộ luồng
  - RAGEvaluator  : Đánh giá chất lượng (answer correctness ≥ 60-70%)
=============================================================
"""

import re
import time
import json
import logging
import warnings
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
from click import prompt
from dotenv import load_dotenv
# from yaml import warnings
load_dotenv()

warnings.filterwarnings("ignore")

logging.basicConfig(level=logging.ERROR)
logging.getLogger("httpx").setLevel(logging.ERROR)
logging.getLogger("langchain").setLevel(logging.ERROR)
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' # Tắt log của TensorFlow nếu có
os.environ['TOKENIZERS_PARALLELISM'] = 'false' # Tắt warning tokenizer

from document_processor import DocumentProcessor, TextChunker, Document, Chunk
from vector_database import VectorDatabase, Embedder

logger = logging.getLogger("RAGPipeline")


# ── Data Classes ─────────────────────────────────────────────
@dataclass
class RAGResponse:
    """Kết quả trả về từ RAGPipeline."""
    question: str
    answer: str
    retrieved_chunks: List[Tuple[Chunk, float]]
    sources: List[str]
    latency_ms: float
    context_used: str = ""

    def pretty_print(self):
        print(f"\n{'='*60}")
        print(f"❓ Câu hỏi   : {self.question}")
        print(f"{'─'*60}")
        print(f"💬 Trả lời   :\n{self.answer}")
        print(f"{'─'*60}")
        print(f"📚 Nguồn     :")
        for i, (chunk, score) in enumerate(self.retrieved_chunks[:3]):
            src = chunk.source.split("/")[-1][:40]
            preview = chunk.text[:80].replace("\n", " ")
            print(f"  [{i+1}] score={score:.4f} │ {src} │ {preview}…")
        print(f"{'─'*60}")
        print(f"⏱  Latency   : {self.latency_ms:.0f}ms")
        print(f"{'='*60}\n")


@dataclass
class EvalResult:
    """Kết quả đánh giá một câu hỏi."""
    question: str
    expected: str
    got: str
    keyword_score: float   # dựa trên từ khoá
    semantic_score: float  # dựa trên embedding similarity
    passed: bool


# ── LLMGenerator ─────────────────────────────────────────────
class LLMGenerator:
    """
    Sinh câu trả lời từ LLM với ngữ cảnh được cung cấp.

    Hỗ trợ nhiều backend:
      - 'anthropic' : Claude API (claude-3-haiku-20240307 mặc định)
      - 'openai'    : GPT-3.5/4
      - 'ollama'    : Model local (llama3, mistral…)

    Prompt template theo chuẩn RAG:
      System: "Bạn là trợ lý. Chỉ dùng CONTEXT được cung cấp để trả lời."
      User  : CONTEXT + QUESTION
    """

    SYSTEM_PROMPT = """Bạn là một trợ lý AI thông minh và chính xác.
Nhiệm vụ: Trả lời câu hỏi CHỈ dựa trên thông tin trong CONTEXT được cung cấp.

Quy tắc:
1. Nếu câu trả lời có trong CONTEXT → trả lời rõ ràng, súc tích.
2. Nếu CONTEXT không đủ thông tin → nói thẳng "Tôi không tìm thấy thông tin này trong tài liệu."
3. KHÔNG bịa thêm thông tin ngoài CONTEXT.
4. Trích dẫn nguồn nếu có thể.
5. Trả lời bằng ngôn ngữ của câu hỏi (Tiếng Việt hoặc English)."""

    PROMPT_TEMPLATE = """CONTEXT (Ngữ cảnh từ tài liệu):
{context}

---
CÂU HỎI: {question}

Hãy trả lời dựa trên CONTEXT ở trên:"""

    def __init__(
        self,
        backend: str = "anthropic",
        model: Optional[str] = None,
        max_tokens: int = 512,
        temperature: float = 0.1,
    ):
        self.backend = backend.lower()
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.logger = logging.getLogger(self.__class__.__name__)

        # Model defaults per backend
        _defaults = {
            "anthropic": "claude-haiku-4-5-20251001",
            "openai": "gpt-3.5-turbo",
            "ollama": "llama3",
        }
        self.model = model or _defaults.get(self.backend, "claude-haiku-4-5-20251001")
        self.logger.info(
            f"LLMGenerator │ backend={self.backend} │ model={self.model}"
        )

    def generate(self, question: str, context: str) -> str:
        """
        Sinh câu trả lời từ LLM.

        Quy trình:
          1. Điền question + context vào PROMPT_TEMPLATE
          2. Gọi LLM tương ứng
          3. Trả về answer text

        Thời gian mục tiêu: < 2000ms (với claude-haiku / gpt-3.5-turbo)
        """
        prompt = self.PROMPT_TEMPLATE.format(
            context=context,
            question=question,
        )

        self.logger.info(f"▶ Gọi LLM │ backend={self.backend} │ model={self.model}")
        self.logger.info(
            f"  Prompt length: {len(prompt)} chars │ "
            f"Context length: {len(context)} chars"
        )
        self.logger.debug(f"  Prompt preview:\n{prompt[:300]}…")

        t0 = time.perf_counter()

        if self.backend == "anthropic":
            answer = self._call_anthropic(prompt)
        elif self.backend == "openai":
            answer = self._call_openai(prompt)
        elif self.backend == "ollama":
            answer = self._call_ollama(prompt)
        elif self.backend == "gemini":
            answer = self._call_gemini(prompt)
        elif self.backend == "groq":
            answer = self._call_groq(prompt)
        else:
            raise ValueError(f"Backend không hỗ trợ: {self.backend}")

        elapsed = (time.perf_counter() - t0) * 1000
        self.logger.info(
            f"✔ LLM trả lời │ {elapsed:.0f}ms │ "
            f"{len(answer.split())} từ"
        )
        self.logger.info(f"  Answer preview: {answer[:150]}…")
        return answer

    def _call_anthropic(self, prompt: str) -> str:
        try:
            import anthropic
        except ImportError:
            raise ImportError("Cần cài: pip install anthropic")

        client = anthropic.Anthropic()
        message = client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            system=self.SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        )
        return message.content[0].text

    def _call_openai(self, prompt: str) -> str:
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("Cần cài: pip install openai")

        client = OpenAI()
        resp = client.chat.completions.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            messages=[
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        )
        return resp.choices[0].message.content

    def _call_ollama(self, prompt: str) -> str:
        """Gọi Ollama local server (mặc định http://localhost:11434)."""
        try:
            import requests
        except ImportError:
            raise ImportError("Cần cài: pip install requests")

        url = "http://localhost:11434/api/generate"
        payload = {
            "model": self.model,
            "prompt": f"{self.SYSTEM_PROMPT}\n\n{prompt}",
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_tokens,
            },
        }
        resp = requests.post(url, json=payload, timeout=60)
        resp.raise_for_status()
        return resp.json()["response"]
    
    def _call_gemini(self, prompt: str) -> str:
        try:
            from google import genai
            from google.genai import types
            import os
        except ImportError:
            raise ImportError("Cần cài: pip install google-genai")

        client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))
        response = client.models.generate_content(
            model=self.model,
            config=types.GenerateContentConfig(
                system_instruction=self.SYSTEM_PROMPT,
                max_output_tokens=self.max_tokens,
                temperature=self.temperature,
            ),
            contents=prompt,
        )
        return response.text
    
    def _call_groq(self, prompt: str) -> str:
        try:
            from groq import Groq
            import os
        except ImportError:
            raise ImportError("Cần cài: pip install groq")
        
        groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        response = groq_client.chat.completions.create(
            messages=[
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            model=self.model,
            temperature=self.temperature,  # Dùng self.temperature cho nhất quán
        )
        return response.choices[0].message.content


# ── RAGPipeline ───────────────────────────────────────────────
class RAGPipeline:
    """
    Orchestrator kết nối toàn bộ RAG pipeline.

    Luồng đầy đủ:
      Offline:  load_documents() → chunking → embedding → build index
      Online:   query() → embed query → retrieve top-k → format context → LLM → answer

    Tối ưu latency:
      - Lazy loading model (chỉ tải khi cần)
      - FAISS brute-force đủ nhanh cho < 50k chunks
      - Claude Haiku / GPT-3.5 cho latency thấp nhất
      - Cache embedding model (không reload giữa các query)
    """

    def __init__(
        self,
        llm_backend: str = "anthropic",
        llm_model: Optional[str] = None,
        embedding_model: Optional[str] = None,
        chunk_size: int = 400,
        chunk_overlap: int = 80,
        top_k: int = 5,
        use_mmr: bool = False,
    ):
        self.top_k = top_k
        self.use_mmr = use_mmr
        self.logger = logging.getLogger(self.__class__.__name__)

        # Khởi tạo các module
        self.processor = DocumentProcessor()
        self.chunker = TextChunker(
            chunk_size=chunk_size,
            overlap=chunk_overlap,
        )
        self.embedder = Embedder(model_name=embedding_model)
        self.db = VectorDatabase(embedder=self.embedder)
        self.generator = LLMGenerator(
            backend=llm_backend,
            model=llm_model,
        )

        self.logger.info(
            f"RAGPipeline khởi tạo │ "
            f"llm={llm_backend} │ "
            f"top_k={top_k} │ "
            f"chunk_size={chunk_size} │ "
            f"overlap={chunk_overlap}"
        )

    # ── Offline: Build index ──────────────────────────────────
    def load_documents(self, sources: List[str]) -> None:
        """
        Nạp tài liệu vào pipeline.
        sources: list of (file paths / URLs / raw text strings)
        """
        self.logger.info(f"\n{'#'*60}")
        self.logger.info(f"# PHASE 1: INDEXING ({len(sources)} nguồn)")
        self.logger.info(f"{'#'*60}")

        all_chunks: List[Chunk] = []
        for i, source in enumerate(sources):
            self.logger.info(f"\n─── Nguồn {i+1}/{len(sources)}: {source[:60]}")
            doc = self.processor.load(source)
            chunks = self.chunker.chunk_document(doc)
            all_chunks.extend(chunks)

        self.logger.info(f"\n─── Tổng: {len(all_chunks)} chunks từ {len(sources)} nguồn")
        self.logger.info("─── Build FAISS index...")
        self.db.build(all_chunks)
        self.logger.info(f"\n{'#'*60}")
        self.logger.info(f"# PHASE 1 HOÀN THÀNH │ Stats: {self.db.get_stats()}")
        self.logger.info(f"{'#'*60}\n")

    def save_index(self, directory: str = "./rag_index") -> None:
        """Lưu index ra đĩa để dùng lại."""
        self.db.save(directory)

    def load_index(self, directory: str = "./rag_index") -> None:
        """Tải index từ đĩa (bỏ qua bước indexing)."""
        self.db.load(directory)

    # ── Online: Query ─────────────────────────────────────────
    def query(self, question: str) -> RAGResponse:
        """
        Xử lý câu hỏi và sinh câu trả lời.

        Luồng chi tiết:
          1. [RETRIEVE] Embed question, tìm top-k chunks liên quan
          2. [FORMAT]   Gộp chunks thành context string
          3. [GENERATE] Gọi LLM với question + context
          4. [RETURN]   Đóng gói RAGResponse
        """
        self.logger.info(f"\n{'#'*60}")
        self.logger.info(f"# PHASE 2: QUERY")
        self.logger.info(f"# Câu hỏi: {question}")
        self.logger.info(f"{'#'*60}")

        t_total = time.perf_counter()

        # ── Bước 1: Retrieve ────────────────────────────────
        self.logger.info("\n[BƯỚC 1/3] Retrieval — tìm chunks liên quan")
        if self.use_mmr:
            results = self.db.search_with_mmr(question, top_k=self.top_k)
        else:
            results = self.db.search(question, top_k=self.top_k)

        # ── Bước 2: Format context ──────────────────────────
        self.logger.info("\n[BƯỚC 2/3] Format context từ chunks")
        context = self._format_context(results)
        self.logger.info(
            f"  Context: {len(context)} chars từ {len(results)} chunks"
        )
        self.logger.info(f"  Context preview:\n{'·'*40}")
        self.logger.info(context[:400] + ("…" if len(context) > 400 else ""))
        self.logger.info(f"{'·'*40}")

        # ── Bước 3: Generate ────────────────────────────────
        self.logger.info("\n[BƯỚC 3/3] LLM Generation")
        answer = self.generator.generate(question, context)

        # ── Kết quả ─────────────────────────────────────────
        total_ms = (time.perf_counter() - t_total) * 1000
        sources = list({c.source for c, _ in results})

        response = RAGResponse(
            question=question,
            answer=answer,
            retrieved_chunks=results,
            sources=sources,
            latency_ms=total_ms,
            context_used=context,
        )

        self.logger.info(f"\n{'#'*60}")
        self.logger.info(f"# QUERY HOÀN THÀNH │ Tổng latency: {total_ms:.0f}ms")
        self.logger.info(f"# {'✅ ĐẠT' if total_ms < 4000 else '⚠️ CHẬM'} (mục tiêu ≤ 4000ms)")
        self.logger.info(f"{'#'*60}\n")

        return response

    def _format_context(self, results: List[Tuple[Chunk, float]]) -> str:
        """Định dạng các chunks thành context string cho LLM."""
        parts = []
        for i, (chunk, score) in enumerate(results):
            src = chunk.source.split("/")[-1][:30]
            parts.append(
                f"[Đoạn {i+1}] (nguồn: {src}, độ liên quan: {score:.3f})\n"
                f"{chunk.text}"
            )
        return "\n\n---\n\n".join(parts)


# ── RAGEvaluator ──────────────────────────────────────────────
class RAGEvaluator:
    """
    Đánh giá chất lượng chatbot RAG với 2 chỉ số:

    1. Keyword Score (nhanh, không cần model):
       - Trích từ khoá quan trọng từ expected answer
       - Kiểm tra % từ khoá xuất hiện trong got answer
       - Ngưỡng pass: ≥ 0.5

    2. Semantic Score (chính xác hơn, cần embedding):
       - Tính cosine similarity giữa embedding(expected) và embedding(got)
       - Ngưỡng pass: ≥ 0.65
       - Nếu không có embedder → dùng keyword score thay thế

    Đánh giá tổng thể PASSED nếu ít nhất 1 trong 2 chỉ số đạt ngưỡng.
    Mục tiêu: ≥ 60-70% câu hỏi trong test set đạt PASSED.
    """

    KEYWORD_THRESHOLD = 0.5
    SEMANTIC_THRESHOLD = 0.65

    def __init__(
        self,
        pipeline: RAGPipeline,
        embedder: Optional[Embedder] = None,
    ):
        self.pipeline = pipeline
        self.embedder = embedder  # dùng để tính semantic score
        self.logger = logging.getLogger(self.__class__.__name__)

    def evaluate(
        self,
        test_cases: List[Dict],
        verbose: bool = True,
    ) -> Dict:
        """
        Đánh giá pipeline trên test set.

        test_cases: List[{"question": str, "expected": str}]

        Trả về:
          {
            "accuracy": float,     # tỷ lệ PASSED
            "avg_keyword_score": float,
            "avg_semantic_score": float,
            "avg_latency_ms": float,
            "results": List[EvalResult],
            "passed": bool,        # True nếu accuracy ≥ 0.65
          }
        """
        self.logger.info(f"\n{'='*60}")
        self.logger.info(f"# ĐÁNH GIÁ PIPELINE – {len(test_cases)} test cases")
        self.logger.info(f"{'='*60}")

        results: List[EvalResult] = []

        for i, tc in enumerate(test_cases):
            question = tc["question"]
            expected = tc["expected"]

            self.logger.info(f"\n[Test {i+1}/{len(test_cases)}] {question}")

            # Chạy pipeline
            try:
                response = self.pipeline.query(question)
                got = response.answer
                latency = response.latency_ms
            except Exception as e:
                self.logger.error(f"  Lỗi: {e}")
                got = ""
                latency = 0

            # Tính điểm
            kw_score = self._keyword_score(expected, got)
            sem_score = self._semantic_score(expected, got)
            passed = kw_score >= self.KEYWORD_THRESHOLD or \
                     sem_score >= self.SEMANTIC_THRESHOLD

            result = EvalResult(
                question=question,
                expected=expected,
                got=got,
                keyword_score=kw_score,
                semantic_score=sem_score,
                passed=passed,
            )
            results.append(result)

            status = "✅ PASS" if passed else "❌ FAIL"
            self.logger.info(
                f"  {status} │ keyword={kw_score:.2f} │ "
                f"semantic={sem_score:.2f} │ latency={latency:.0f}ms"
            )
            if verbose:
                self.logger.info(f"  Expected: {expected[:100]}")
                self.logger.info(f"  Got     : {got[:100]}")

        # Tổng hợp
        n_passed = sum(r.passed for r in results)
        accuracy = n_passed / len(results) if results else 0

        summary = {
            "total": len(results),
            "passed": n_passed,
            "accuracy": round(accuracy, 4),
            "avg_keyword_score": round(
                sum(r.keyword_score for r in results) / len(results), 4
            ),
            "avg_semantic_score": round(
                sum(r.semantic_score for r in results) / len(results), 4
            ),
            "target_met": accuracy >= 0.60,
            "results": results,
        }

        self.logger.info(f"\n{'='*60}")
        self.logger.info(f"# KẾT QUẢ ĐÁNH GIÁ")
        self.logger.info(f"  Accuracy     : {accuracy:.1%} ({n_passed}/{len(results)})")
        self.logger.info(f"  Keyword avg  : {summary['avg_keyword_score']:.3f}")
        self.logger.info(f"  Semantic avg : {summary['avg_semantic_score']:.3f}")
        self.logger.info(
            f"  Target ≥60%  : {'✅ ĐẠT' if summary['target_met'] else '❌ CHƯA ĐẠT'}"
        )
        self.logger.info(f"{'='*60}\n")

        return summary

    def _keyword_score(self, expected: str, got: str) -> float:
        """
        Tính tỷ lệ từ khoá quan trọng của expected xuất hiện trong got.
        Loại bỏ stop words phổ biến trước khi so sánh.
        """
        STOP_WORDS = {
            "là", "và", "của", "trong", "có", "được", "một",
            "các", "để", "với", "này", "cho", "từ", "the", "a",
            "an", "is", "are", "was", "were", "be", "been",
            "it", "in", "on", "at", "to", "of", "for",
        }

        def extract_keywords(text: str) -> set:
            words = re.findall(r'\b\w+\b', text.lower())
            return {w for w in words if w not in STOP_WORDS and len(w) > 2}

        expected_kw = extract_keywords(expected)
        got_kw = extract_keywords(got)

        if not expected_kw:
            return 0.0
        overlap = expected_kw & got_kw
        return len(overlap) / len(expected_kw)

    def _semantic_score(self, expected: str, got: str) -> float:
        """
        Tính cosine similarity giữa embedding của expected và got.
        Trả về 0.0 nếu embedder không khả dụng.
        """
        if self.embedder is None:
            return self._keyword_score(expected, got)  # fallback

        try:
            import numpy as np
            vecs = self.embedder.embed_texts([expected, got])
            # Đã L2-normalize → inner product = cosine similarity
            score = float(np.dot(vecs[0], vecs[1]))
            return max(0.0, score)  # clip về 0 nếu âm
        except Exception as e:
            self.logger.warning(f"Semantic score lỗi: {e}, dùng keyword fallback")
            return self._keyword_score(expected, got)


# ── Main demo & test ─────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("DEMO HOÀN CHỈNH: RAG Pipeline End-to-End")
    print("=" * 60)

    # Corpus demo (thay bằng PDF/URL thực tế)
    SAMPLE_DOCS = [
        """
        Retrieval-Augmented Generation (RAG) là kiến trúc kết hợp hai thành phần:
        hệ thống truy xuất thông tin (retrieval) và mô hình ngôn ngữ lớn (LLM).
        RAG cho phép mô hình tham chiếu đến cơ sở dữ liệu bên ngoài thay vì
        chỉ dựa vào kiến thức được học trong quá trình huấn luyện.

        Quy trình RAG gồm 2 giai đoạn chính: indexing (offline) và querying (online).
        Giai đoạn indexing: tài liệu được chia thành chunks, mã hoá thành vectors
        và lưu vào vector store như FAISS hoặc ChromaDB.

        Giai đoạn querying: câu hỏi của người dùng được mã hoá, so sánh với
        các vectors trong store bằng cosine similarity, lấy top-k chunks liên quan
        nhất làm ngữ cảnh, rồi cùng câu hỏi được đưa vào LLM để sinh câu trả lời.

        FAISS (Facebook AI Similarity Search) là thư viện tìm kiếm vector hiệu năng cao
        do Facebook Research phát triển. FAISS hỗ trợ nhiều loại index khác nhau:
        IndexFlatL2 cho khoảng cách Euclidean, IndexFlatIP cho inner product,
        IndexIVFFlat cho tìm kiếm xấp xỉ nhanh với corpus lớn.

        Cosine similarity đo độ tương đồng hướng giữa hai vector bất kể độ lớn.
        Giá trị 1.0 nghĩa là hai vector cùng hướng hoàn toàn (rất giống nhau).
        Sau khi L2-normalize vector, inner product bằng cosine similarity.

        Sentence Transformers là thư viện Python phổ biến để tạo embeddings.
        Mô hình paraphrase-multilingual-MiniLM-L12-v2 hỗ trợ hơn 50 ngôn ngữ
        bao gồm Tiếng Việt với 384 chiều và chất lượng tốt trên CPU.

        Text chunking là bước quan trọng trong RAG. Sliding window chunking
        sử dụng overlap để đảm bảo ngữ cảnh không bị mất ở ranh giới chunks.
        Chunk size thường từ 256-512 tokens, overlap 10-20% chunk size.

        LLM trong RAG đóng vai trò generator: nhận ngữ cảnh + câu hỏi,
        tổng hợp câu trả lời chính xác dựa trên thông tin được cung cấp.
        Các mô hình phổ biến: Claude (Anthropic), GPT (OpenAI), Llama (Meta).
        """,
    ]

    # === Khởi tạo pipeline ===
    pipeline = RAGPipeline(
        llm_backend="groq",
        llm_model="llama-3.1-8b-instant",
        chunk_size=150,
        chunk_overlap=30,
        top_k=4,
    )

    # === Indexing ===
    pipeline.load_documents(SAMPLE_DOCS)

    # === Test queries ===
    test_questions = [
        "RAG là gì và hoạt động như thế nào?",
        "FAISS là gì? Loại index nào phù hợp với corpus lớn?",
        "Cosine similarity được tính như thế nào?",
        "Tại sao cần overlap trong text chunking?",
    ]

    print("\n" + "="*60)
    print("CHẠY TEST QUERIES")
    print("="*60)

    for q in test_questions:
        response = pipeline.query(q)
        response.pretty_print()

    # === Đánh giá chất lượng ===
    test_cases = [
        {
            "question": "RAG viết tắt của gì?",
            "expected": "RAG là viết tắt của Retrieval-Augmented Generation, kết hợp hệ thống truy xuất và LLM",
        },
        {
            "question": "FAISS do ai phát triển?",
            "expected": "FAISS do Facebook Research phát triển, hỗ trợ tìm kiếm vector hiệu năng cao",
        },
        {
            "question": "Chunk size nên là bao nhiêu?",
            "expected": "Chunk size thường từ 256-512 tokens với overlap 10-20%",
        },
        {
            "question": "Mô hình embedding nào hỗ trợ Tiếng Việt?",
            "expected": "paraphrase-multilingual-MiniLM-L12-v2 hỗ trợ hơn 50 ngôn ngữ bao gồm Tiếng Việt",
        },
    ]

    evaluator = RAGEvaluator(
        pipeline=pipeline,
        embedder=pipeline.embedder,
    )
    summary = evaluator.evaluate(test_cases, verbose=True)

    print(f"\n{'='*60}")
    print(f"TỔNG KẾT ĐÁNH GIÁ")
    print(f"  Accuracy     : {summary['accuracy']:.1%}")
    print(f"  Keyword avg  : {summary['avg_keyword_score']:.3f}")
    print(f"  Semantic avg : {summary['avg_semantic_score']:.3f}")
    print(f"  Target ≥60%  : {'✅ ĐẠT' if summary['target_met'] else '❌ CHƯA ĐẠT'}")
    print(f"{'='*60}")

"""
=============================================================
Module 2: Embedder + VectorDatabase (FAISS)
=============================================================
Chức năng:
  - Embedder: Chuyển text → vector dày đặc (dense vector)
    dùng sentence-transformers (multilingual, chạy local)
  - VectorDatabase: Lưu & truy xuất vector bằng FAISS
    với tìm kiếm Cosine Similarity

Giải thích Cosine Similarity:
  Cho 2 vector u, v ∈ ℝⁿ:
    cosine_sim(u, v) = (u · v) / (‖u‖ × ‖v‖)
  Giá trị ∈ [-1, 1]:
    1.0  → cùng hướng (rất giống nhau)
    0.0  → vuông góc (không liên quan)
   -1.0  → ngược hướng

  Trong RAG, ta dùng IndexFlatIP của FAISS sau khi L2-normalize
  vector → Inner Product trở thành Cosine Similarity.
  Điều này cho phép tìm k chunks "liên quan nhất" với query.
=============================================================
"""

import os
import time
import json
import pickle
import logging
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional

from document_processor import Chunk

logger = logging.getLogger("VectorDatabase")


# ── Embedder ──────────────────────────────────────────────────
class Embedder:
    """
    Tạo vector embedding cho text dùng SentenceTransformers.

    Mô hình mặc định: 'paraphrase-multilingual-MiniLM-L12-v2'
      - Hỗ trợ 50+ ngôn ngữ bao gồm Tiếng Việt
      - 384 chiều, nhẹ ~120MB, chạy tốt trên CPU
      - Chất lượng cao cho semantic search

    Thay thế cho hiệu năng cao hơn:
      - 'bge-m3'                 → đa ngôn ngữ, chất lượng cao hơn
      - 'text-embedding-3-small' → OpenAI API (cần key)
    """

    MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"

    def __init__(self, model_name: Optional[str] = None, batch_size: int = 64):
        self.model_name = model_name or self.MODEL_NAME
        self.batch_size = batch_size
        self.logger = logging.getLogger(self.__class__.__name__)
        self._model = None  # Lazy loading

    @property
    def model(self):
        """Lazy load model lần đầu tiên sử dụng."""
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError:
                raise ImportError(
                    "Cần cài: pip install sentence-transformers"
                )
            self.logger.info(f"▶ Tải model embedding: {self.model_name}")
            t0 = time.perf_counter()
            self._model = SentenceTransformer(self.model_name)
            elapsed = time.perf_counter() - t0
            self.logger.info(
                f"✔ Model tải xong │ dim={self.embedding_dim} │ {elapsed:.1f}s"
            )
        return self._model

    @property
    def embedding_dim(self) -> int:
        return self.model.get_sentence_embedding_dimension()

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """
        Chuyển danh sách văn bản thành ma trận vector đã L2-normalize.

        Trả về: np.ndarray shape (N, D) dtype float32
          N = số văn bản
          D = chiều embedding (384 với mô hình mặc định)
        """
        t0 = time.perf_counter()
        self.logger.info(f"▶ Embedding {len(texts)} texts (batch={self.batch_size})")

        # Encode theo batch để tiết kiệm bộ nhớ
        vectors = self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=len(texts) > 50,
            convert_to_numpy=True,
            normalize_embeddings=True,   # L2-normalize → cosine = inner product
        )

        vectors = vectors.astype(np.float32)
        elapsed = time.perf_counter() - t0
        self.logger.info(
            f"✔ Embedding xong │ shape={vectors.shape} │ {elapsed:.2f}s "
            f"│ {elapsed/len(texts)*1000:.1f}ms/text"
        )
        return vectors

    def embed_query(self, query: str) -> np.ndarray:
        """Embed một câu query, trả về vector 1D shape (D,)."""
        self.logger.info(f"  Query embed: '{query[:80]}'")
        vec = self.model.encode(
            query,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return vec.astype(np.float32)


# ── VectorDatabase ────────────────────────────────────────────
class VectorDatabase:
    """
    Cơ sở dữ liệu vector dùng FAISS IndexFlatIP.

    IndexFlatIP (Inner Product):
      - Sau khi L2-normalize, inner product = cosine similarity
      - Tìm kiếm brute-force exact: đảm bảo kết quả chính xác 100%
      - Phù hợp cho corpus < 500k chunks
      - Muốn nhanh hơn với corpus lớn: chuyển sang IndexIVFFlat

    Cấu trúc lưu trữ:
      self._index    : FAISS index (chứa vectors)
      self._chunks   : List[Chunk] (metadata của từng vector)
      Hai cấu trúc này được giữ đồng bộ theo chunk_id
    """

    def __init__(self, embedder: Optional[Embedder] = None):
        self.embedder = embedder or Embedder()
        self._index = None
        self._chunks: List[Chunk] = []
        self.logger = logging.getLogger(self.__class__.__name__)

    @property
    def size(self) -> int:
        return len(self._chunks)

    # ── Build ─────────────────────────────────────────────────
    def build(self, chunks: List[Chunk]) -> None:
        """
        Tạo FAISS index từ danh sách chunks.
        Đây là bước 'offline indexing' nặng nhất về tính toán.

        Quy trình:
          1. Trích text từ mỗi chunk
          2. Batch-embed tất cả texts
          3. Tạo IndexFlatIP với số chiều D
          4. Thêm tất cả vectors vào index
        """
        try:
            import faiss
        except ImportError:
            raise ImportError("Cần cài: pip install faiss-cpu")

        if not chunks:
            raise ValueError("Danh sách chunks rỗng!")

        t0 = time.perf_counter()
        self.logger.info(f"▶ Bắt đầu build index │ {len(chunks)} chunks")

        # Bước 1: Lấy texts
        texts = [c.text for c in chunks]

        # Bước 2: Embed
        self.logger.info("  → Bước 1/3: Tạo embeddings...")
        vectors = self.embedder.embed_texts(texts)

        # Bước 3: Tạo FAISS index
        self.logger.info(f"  → Bước 2/3: Tạo FAISS IndexFlatIP (dim={vectors.shape[1]})...")
        self._index = faiss.IndexFlatIP(vectors.shape[1])

        # Bước 4: Add vectors
        self.logger.info(f"  → Bước 3/3: Thêm {len(vectors)} vectors vào index...")
        self._index.add(vectors)
        self._chunks = list(chunks)

        elapsed = time.perf_counter() - t0
        self.logger.info(
            f"✔ Index xây xong │ {self._index.ntotal} vectors │ "
            f"dim={vectors.shape[1]} │ {elapsed:.2f}s"
        )

    # ── Search ────────────────────────────────────────────────
    def search(
        self, query: str, top_k: int = 5
    ) -> List[Tuple[Chunk, float]]:
        """
        Tìm kiếm top_k chunks gần nhất với query.

        Thuật toán:
          1. Embed query → vector q ∈ ℝᴰ (đã L2-normalize)
          2. FAISS tính cosine_sim(q, vᵢ) cho mọi i
             (inner product của 2 vector normalized = cosine sim)
          3. Trả về k chunk có điểm cao nhất

        Trả về: List of (Chunk, score) sắp xếp theo score giảm dần
          score ∈ [0, 1] vì đã normalize (score cao = liên quan nhiều)
        """
        if self._index is None or self._index.ntotal == 0:
            raise RuntimeError("Index chưa được build! Gọi build() trước.")

        t0 = time.perf_counter()
        self.logger.info(f"\n{'─'*50}")
        self.logger.info(f"▶ Tìm kiếm: '{query[:80]}'")
        self.logger.info(f"  top_k={top_k} │ index_size={self._index.ntotal}")

        # Embed query
        q_vec = self.embedder.embed_query(query)
        q_vec = q_vec.reshape(1, -1)  # FAISS cần shape (1, D)

        # FAISS search: scores và indices
        self.logger.info("  → Chạy FAISS IndexFlatIP search...")
        scores, indices = self._index.search(q_vec, top_k)

        # Ghép kết quả
        results = []
        for rank, (idx, score) in enumerate(
            zip(indices[0], scores[0])
        ):
            if idx == -1:  # FAISS trả -1 nếu không đủ kết quả
                continue
            chunk = self._chunks[idx]
            results.append((chunk, float(score)))
            self.logger.info(
                f"  #{rank+1} │ chunk_id={chunk.chunk_id:03d} "
                f"│ cosine={score:.4f} "
                f"│ {chunk.text[:70].replace(chr(10),' ')}…"
            )

        elapsed = time.perf_counter() - t0
        self.logger.info(f"✔ Search xong │ {elapsed*1000:.1f}ms\n{'─'*50}")
        return results

    # ── MMR Reranking ─────────────────────────────────────────
    def search_with_mmr(
        self,
        query: str,
        top_k: int = 5,
        fetch_k: int = 20,
        lambda_mult: float = 0.6,
    ) -> List[Tuple[Chunk, float]]:
        """
        Maximal Marginal Relevance (MMR) — tránh trả về chunks
        quá giống nhau (đa dạng hoá kết quả).

        Công thức MMR:
          MMR = argmax [ λ·sim(q, cᵢ) − (1−λ)·max_{cⱼ∈S} sim(cᵢ, cⱼ) ]
          S = tập chunks đã chọn, λ ∈ [0,1]
          λ cao → ưu tiên relevance; λ thấp → ưu tiên diversity

        Thường dùng khi corpus có nhiều đoạn trùng lặp nội dung.
        """
        self.logger.info(
            f"▶ MMR Search: fetch_k={fetch_k}, λ={lambda_mult}"
        )

        # Lấy fetch_k candidates trước
        q_vec = self.embedder.embed_query(query).reshape(1, -1)
        scores, indices = self._index.search(q_vec, min(fetch_k, self.size))

        # Lấy vectors của candidates
        import faiss
        candidate_vecs = np.zeros(
            (len(indices[0]), q_vec.shape[1]), dtype=np.float32
        )
        for i, idx in enumerate(indices[0]):
            if idx != -1:
                self._index.reconstruct(int(idx), candidate_vecs[i])

        # MMR selection
        selected_indices = []
        selected_vecs = []
        remaining = list(range(len(indices[0])))

        for _ in range(min(top_k, len(remaining))):
            best_idx = None
            best_score = -float("inf")

            for r in remaining:
                rel_score = scores[0][r]  # relevance với query
                if selected_vecs:
                    # Tính max similarity với các chunk đã chọn
                    selected_mat = np.vstack(selected_vecs)
                    redundancy = float(
                        np.max(candidate_vecs[r] @ selected_mat.T)
                    )
                else:
                    redundancy = 0.0

                mmr_score = (
                    lambda_mult * rel_score
                    - (1 - lambda_mult) * redundancy
                )
                if mmr_score > best_score:
                    best_score = mmr_score
                    best_idx = r

            if best_idx is not None:
                selected_indices.append(best_idx)
                selected_vecs.append(candidate_vecs[best_idx])
                remaining.remove(best_idx)

        results = []
        for sel_idx in selected_indices:
            orig_idx = indices[0][sel_idx]
            if orig_idx != -1:
                chunk = self._chunks[orig_idx]
                score = float(scores[0][sel_idx])
                results.append((chunk, score))
                self.logger.info(
                    f"  MMR │ chunk_id={chunk.chunk_id:03d} "
                    f"│ score={score:.4f} │ {chunk.text[:60]}…"
                )

        return results

    # ── Persistence ───────────────────────────────────────────
    def save(self, directory: str) -> None:
        """Lưu index và metadata ra đĩa."""
        try:
            import faiss
        except ImportError:
            raise ImportError("Cần cài: pip install faiss-cpu")

        save_dir = Path(directory)
        save_dir.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self._index, str(save_dir / "index.faiss"))

        with open(save_dir / "chunks.pkl", "wb") as f:
            pickle.dump(self._chunks, f)

        meta = {
            "size": self.size,
            "embedding_model": self.embedder.model_name,
            "index_type": "IndexFlatIP",
        }
        with open(save_dir / "meta.json", "w") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)

        self.logger.info(f"✔ Đã lưu database → {directory}")

    def load(self, directory: str) -> None:
        """Tải index và metadata từ đĩa."""
        try:
            import faiss
        except ImportError:
            raise ImportError("Cần cài: pip install faiss-cpu")

        load_dir = Path(directory)
        self._index = faiss.read_index(str(load_dir / "index.faiss"))

        with open(load_dir / "chunks.pkl", "rb") as f:
            self._chunks = pickle.load(f)

        self.logger.info(
            f"✔ Tải database từ {directory} │ {self.size} chunks"
        )

    def get_stats(self) -> dict:
        """Thống kê nhanh về database."""
        if not self._chunks:
            return {"status": "empty"}
        token_counts = [c.token_count for c in self._chunks]
        return {
            "total_chunks": self.size,
            "avg_tokens": round(np.mean(token_counts), 1),
            "min_tokens": min(token_counts),
            "max_tokens": max(token_counts),
            "index_type": "IndexFlatIP",
            "embedding_model": self.embedder.model_name,
            "embedding_dim": self.embedder.embedding_dim,
        }


# ── Quick demo ────────────────────────────────────────────────
if __name__ == "__main__":
    from document_processor import DocumentProcessor, TextChunker

    print("=" * 60)
    print("DEMO: Embedder + VectorDatabase")
    print("=" * 60)

    sample = """
    Machine Learning là một nhánh của trí tuệ nhân tạo cho phép
    máy tính học từ dữ liệu mà không cần lập trình tường minh.

    Deep Learning sử dụng mạng nơ-ron sâu với nhiều lớp ẩn.
    Các lớp này học các đặc trưng ngày càng trừu tượng hơn.

    Natural Language Processing (NLP) giúp máy tính hiểu và xử lý
    ngôn ngữ tự nhiên của con người, bao gồm tiếng Việt.

    Computer Vision là lĩnh vực AI xử lý và phân tích hình ảnh,
    ứng dụng trong nhận diện khuôn mặt và xe tự lái.

    Reinforcement Learning là phương pháp huấn luyện agent tương tác
    với môi trường để tối đa hoá phần thưởng tích luỹ.
    """ * 5

    processor = DocumentProcessor()
    doc = processor.load(sample)

    chunker = TextChunker(chunk_size=60, overlap=10)
    chunks = chunker.chunk_document(doc)

    db = VectorDatabase()
    db.build(chunks)

    print(f"\nStats: {db.get_stats()}\n")

    query = "Deep Learning là gì?"
    results = db.search(query, top_k=3)

    print(f"\nKết quả cho: '{query}'")
    for chunk, score in results:
        print(f"  Score={score:.4f} │ {chunk.text[:100]}…\n")

"""
=============================================================
Module 1: DocumentProcessor + TextChunker
=============================================================
Chức năng:
  - Đọc tài liệu từ PDF (PyMuPDF) hoặc URL (requests + BS4)
  - Làm sạch văn bản (loại bỏ ký tự rác, chuẩn hoá khoảng trắng)
  - Cắt văn bản thành chunk bằng thuật toán Sliding Window
    có overlap để bảo toàn ngữ cảnh giữa các đoạn

Thuật toán Sliding Window:
  Cho chuỗi tokens T = [t1, t2, ..., tN]:
    window_start = 0
    while window_start < N:
        chunk = T[window_start : window_start + chunk_size]
        lưu chunk
        window_start += (chunk_size - overlap)
  → overlap đảm bảo câu bị cắt ngang vẫn xuất hiện đủ ở chunk tiếp theo
=============================================================
"""

import re
import time
import logging
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass, field

# ── Logging ──────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s │ %(name)s │ %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("DocumentProcessor")


# ── Data Classes ─────────────────────────────────────────────
@dataclass
class Document:
    """Tài liệu gốc sau khi đọc vào."""
    source: str               # đường dẫn file hoặc URL
    raw_text: str             # văn bản thô
    metadata: Dict = field(default_factory=dict)

    @property
    def word_count(self) -> int:
        return len(self.raw_text.split())


@dataclass
class Chunk:
    """Một đoạn văn bản đã được cắt."""
    chunk_id: int
    text: str
    source: str
    start_token: int          # vị trí token bắt đầu trong tài liệu gốc
    end_token: int
    metadata: Dict = field(default_factory=dict)

    @property
    def token_count(self) -> int:
        return len(self.text.split())


# ── DocumentProcessor ────────────────────────────────────────
class DocumentProcessor:
    """
    Đọc tài liệu từ nhiều nguồn và trả về đối tượng Document.

    Hỗ trợ:
      - .pdf  → dùng PyMuPDF (fitz)
      - .txt  → đọc thẳng
      - URL   → requests + BeautifulSoup
      - str   → coi là văn bản thuần tuý (tiện cho demo/test)
    """

    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)

    # ── Public API ────────────────────────────────────────────
    def load(self, source: str) -> Document:
        """
        Nhận vào đường dẫn file, URL, hoặc chuỗi văn bản.
        Trả về Document đã làm sạch.
        """
        t0 = time.perf_counter()
        self.logger.info(f"▶ Bắt đầu đọc tài liệu: {source[:80]}")

        if source.startswith("http://") or source.startswith("https://"):
            raw = self._load_url(source)
        elif len(source) <= 512 and source.endswith(".pdf") and Path(source).exists():
            raw = self._load_pdf(source)
        elif len(source) <= 512 and Path(source).exists():
            raw = Path(source).read_text(encoding="utf-8")
        else:
            # Giả sử là raw text (hữu ích cho test)
            self.logger.info("  → Nguồn là văn bản thuần tuý (raw text mode)")
            raw = source

        cleaned = self._clean_text(raw)
        doc = Document(source=source, raw_text=cleaned)

        elapsed = time.perf_counter() - t0
        self.logger.info(
            f"✔ Đọc xong │ {doc.word_count:,} từ │ {elapsed:.3f}s"
        )
        return doc

    # ── Private helpers ───────────────────────────────────────
    def _load_pdf(self, path: str) -> str:
        """Trích xuất text từ PDF bằng PyMuPDF."""
        try:
            import fitz  # PyMuPDF
        except ImportError:
            raise ImportError(
                "Cần cài PyMuPDF: pip install pymupdf"
            )

        self.logger.info(f"  → Đọc PDF: {path}")
        doc = fitz.open(path)
        pages_text = []
        for page_num, page in enumerate(doc):
            text = page.get_text()
            pages_text.append(text)
            self.logger.debug(f"    Trang {page_num + 1}: {len(text)} ký tự")

        doc.close()
        full_text = "\n\n".join(pages_text)
        self.logger.info(f"  → PDF: {len(doc)} trang, {len(full_text):,} ký tự")
        return full_text

    def _load_url(self, url: str) -> str:
        """Tải trang web và trích xuất text."""
        try:
            import requests
            from bs4 import BeautifulSoup
        except ImportError:
            raise ImportError(
                "Cần cài: pip install requests beautifulsoup4"
            )

        self.logger.info(f"  → Tải URL: {url}")
        headers = {"User-Agent": "Mozilla/5.0 RAG-Bot/1.0"}
        resp = requests.get(url, headers=headers, timeout=15)
        resp.raise_for_status()

        soup = BeautifulSoup(resp.text, "html.parser")
        # Loại bỏ script, style, nav
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()

        text = soup.get_text(separator="\n")
        self.logger.info(f"  → URL OK: {len(text):,} ký tự raw")
        return text

    def _clean_text(self, text: str) -> str:
        """
        Làm sạch văn bản:
          1. Chuẩn hoá Unicode (xoá ký tự không in được)
          2. Loại bỏ nhiều khoảng trắng liên tiếp
          3. Giảm số dòng trống liên tiếp xuống tối đa 2
        """
        # Xoá ký tự điều khiển (giữ lại \n, \t)
        text = re.sub(r"[^\S\n\t ]+", " ", text)
        # Nhiều space → 1 space
        text = re.sub(r"[ \t]+", " ", text)
        # Nhiều dòng trống → 2 dòng trống tối đa
        text = re.sub(r"\n{3,}", "\n\n", text)
        # Trim đầu cuối
        text = text.strip()
        return text


# ── TextChunker ───────────────────────────────────────────────
class TextChunker:
    """
    Cắt văn bản thành các chunk bằng thuật toán Sliding Window.

    Tham số:
      chunk_size  (int): Số token tối đa mỗi chunk. Mặc định = 400
      overlap     (int): Số token lặp lại giữa chunk liên tiếp. Mặc định = 80
      min_chunk   (int): Loại bỏ chunk quá ngắn (< min_chunk token). Mặc định = 30

    Ví dụ với chunk_size=5, overlap=2 và text "A B C D E F G H":
      Tokens = [A, B, C, D, E, F, G, H]
      Chunk 0: [A, B, C, D, E]   (start=0)
      Chunk 1: [D, E, F, G, H]   (start=3 = 5-2)
      → D, E xuất hiện ở cả 2 chunk → bảo toàn ngữ cảnh biên
    """

    def __init__(
        self,
        chunk_size: int = 400,
        overlap: int = 80,
        min_chunk: int = 30,
    ):
        if overlap >= chunk_size:
            raise ValueError("overlap phải nhỏ hơn chunk_size")
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.min_chunk = min_chunk
        self.logger = logging.getLogger(self.__class__.__name__)

    def chunk_document(self, doc: Document) -> List[Chunk]:
        """
        Nhận Document, trả về danh sách Chunk.
        Tự động phân chia theo ranh giới đoạn văn trước,
        sau đó áp Sliding Window nếu đoạn văn vẫn còn dài.
        """
        t0 = time.perf_counter()
        self.logger.info(
            f"▶ Bắt đầu chunking │ chunk_size={self.chunk_size} "
            f"│ overlap={self.overlap}"
        )

        # Bước 1: Tách theo đoạn văn (\n\n) để giữ ranh giới tự nhiên
        paragraphs = [p.strip() for p in doc.raw_text.split("\n\n") if p.strip()]
        self.logger.info(f"  → {len(paragraphs)} đoạn văn sau khi tách")

        # Bước 2: Gộp đoạn ngắn lại cho đến khi đủ chunk_size
        merged_segments = self._merge_short_paragraphs(paragraphs)
        self.logger.info(f"  → {len(merged_segments)} segment sau merge")

        # Bước 3: Sliding Window trên mỗi segment quá dài
        all_chunks: List[Chunk] = []
        for seg in merged_segments:
            sub_chunks = self._sliding_window(seg)
            all_chunks.extend(sub_chunks)

        # Bước 4: Đánh ID, gắn metadata, lọc chunk quá ngắn
        final_chunks = []
        chunk_id = 0
        for chunk_text in all_chunks:
            tokens = chunk_text.split()
            if len(tokens) < self.min_chunk:
                self.logger.debug(
                    f"  ↷ Bỏ chunk quá ngắn ({len(tokens)} tokens): "
                    f"{chunk_text[:50]}…"
                )
                continue
            # Tìm vị trí token trong doc gốc (xấp xỉ)
            doc_tokens = doc.raw_text.split()
            start = self._find_token_position(doc_tokens, tokens[:5])
            end = start + len(tokens)

            final_chunks.append(Chunk(
                chunk_id=chunk_id,
                text=chunk_text,
                source=doc.source,
                start_token=start,
                end_token=end,
                metadata={"doc_source": doc.source},
            ))

            self.logger.info(
                f"  Chunk #{chunk_id:03d} │ {len(tokens):>4} tokens │ "
                f"[{start}:{end}] │ {chunk_text[:60].replace(chr(10),' ')}…"
            )
            chunk_id += 1

        elapsed = time.perf_counter() - t0
        self.logger.info(
            f"✔ Chunking xong │ {len(final_chunks)} chunks │ {elapsed:.3f}s"
        )
        return final_chunks

    def chunk_multiple(self, docs: List[Document]) -> List[Chunk]:
        """Xử lý nhiều tài liệu cùng lúc."""
        all_chunks = []
        for i, doc in enumerate(docs):
            self.logger.info(f"─── Tài liệu {i+1}/{len(docs)}: {doc.source[:60]}")
            chunks = self.chunk_document(doc)
            all_chunks.extend(chunks)
        self.logger.info(f"✔ Tổng cộng: {len(all_chunks)} chunks từ {len(docs)} tài liệu")
        return all_chunks

    # ── Private helpers ───────────────────────────────────────
    def _merge_short_paragraphs(self, paragraphs: List[str]) -> List[str]:
        """
        Gộp các đoạn ngắn cạnh nhau cho đến khi tổng >= chunk_size token.
        Giảm số lần sliding window phải chạy.
        """
        segments = []
        buffer = ""
        for para in paragraphs:
            candidate = (buffer + "\n\n" + para).strip() if buffer else para
            if len(candidate.split()) <= self.chunk_size * 1.5:
                buffer = candidate
            else:
                if buffer:
                    segments.append(buffer)
                buffer = para
        if buffer:
            segments.append(buffer)
        return segments

    def _sliding_window(self, text: str) -> List[str]:
        """
        Áp dụng Sliding Window tokenisation.
        Token ở đây = word (split by whitespace) để đơn giản;
        production nên dùng tiktoken cho accuracy cao hơn.
        """
        tokens = text.split()
        if len(tokens) <= self.chunk_size:
            return [text]

        chunks = []
        stride = self.chunk_size - self.overlap  # bước trượt
        start = 0
        while start < len(tokens):
            end = min(start + self.chunk_size, len(tokens))
            chunk_tokens = tokens[start:end]
            chunks.append(" ".join(chunk_tokens))
            if end == len(tokens):
                break
            start += stride
        return chunks

    @staticmethod
    def _find_token_position(doc_tokens: List[str], prefix: List[str]) -> int:
        """Tìm vị trí xấp xỉ của chunk trong doc gốc (best-effort)."""
        if not prefix:
            return 0
        target = " ".join(prefix)
        for i in range(len(doc_tokens) - len(prefix) + 1):
            if " ".join(doc_tokens[i:i+len(prefix)]) == target:
                return i
        return 0


# ── Quick demo ────────────────────────────────────────────────
if __name__ == "__main__":
    sample_text = """
    Trí tuệ nhân tạo (AI) đang thay đổi cách chúng ta làm việc và học tập.
    Các mô hình ngôn ngữ lớn như GPT và Claude có thể hiểu và tạo ra văn bản
    một cách tự nhiên, mở ra nhiều ứng dụng mới trong giáo dục, y tế và kinh doanh.

    Học máy (Machine Learning) là nền tảng của AI hiện đại. Thay vì lập trình
    cứng nhắc, các mô hình học từ dữ liệu và cải thiện dự đoán theo thời gian.
    Deep Learning sử dụng mạng neural nhiều lớp để học các đặc trưng phức tạp.

    RAG (Retrieval-Augmented Generation) kết hợp khả năng truy xuất thông tin
    từ cơ sở dữ liệu với khả năng sinh văn bản của LLM. Điều này giúp mô hình
    cung cấp câu trả lời chính xác hơn dựa trên nguồn tài liệu cụ thể thay vì
    chỉ dựa vào kiến thức được học trong quá trình huấn luyện.
    """ * 10  # Nhân lên để test chunking

    print("=" * 60)
    print("DEMO: DocumentProcessor + TextChunker")
    print("=" * 60)

    processor = DocumentProcessor()
    doc = processor.load(sample_text)
    print(f"\nDocument: {doc.word_count} từ\n")

    chunker = TextChunker(chunk_size=100, overlap=20, min_chunk=15)
    chunks = chunker.chunk_document(doc)

    print(f"\n{'─'*60}")
    print(f"Kết quả: {len(chunks)} chunks")
    print(f"Chunk đầu tiên:\n{chunks[0].text[:200]}…")

# RAG Chatbot System

Hệ thống chatbot thông minh sử dụng kiến trúc RAG (Retrieval-Augmented Generation) để trả lời câu hỏi dựa trên tài liệu.

## Tính năng

- Đọc tài liệu từ PDF, URL, hoặc raw text
- Text chunking với thuật toán Sliding Window
- Vector search bằng FAISS + Sentence Transformers
- Hỗ trợ nhiều LLM backend: Groq, Gemini, Claude, OpenAI, Ollama
- Evaluator tự động đánh giá accuracy >= 60-70%
- Log pipeline đầy đủ cho debugging

## Cài đặt

Clone repo:
```bash
git clone <your-repo-url>
cd rag_system
```

Tạo virtual environment:
```bash
conda create -n rag_system python=3.10
conda activate rag_system
```

Cài thư viện:
```bash
pip install -r requirements.txt
```

## Cấu hình

Tạo file `.env` trong thư mục gốc:

```
GROQ_API_KEY=gsk_xxxxxxxxxxxxx
```

Hoặc chọn backend khác:
```
GOOGLE_API_KEY=AIzaSyxxxxxxxxx
ANTHROPIC_API_KEY=sk-ant-xxxxxxx
OPENAI_API_KEY=sk-xxxxxxxxxxxxxxx
```

## Chạy

```bash
python rag_pipeline.py
```

## Cấu trúc code

```
rag_system/
├── document_processor.py   # Đọc tài liệu + chunking
├── vector_database.py      # Embedding + FAISS search
├── rag_pipeline.py         # Orchestrator + Evaluator
├── requirements.txt
└── README.md
```

## Tùy chỉnh

Trong `rag_pipeline.py`, sửa:

### Đổi LLM backend:
```python
pipeline = RAGPipeline(
    llm_backend="groq",
    llm_model="llama-3.3-70b-versatile",
    chunk_size=150,
    chunk_overlap=30,
    top_k=4,
)
```

### Đổi tài liệu nguồn:
```python
SAMPLE_DOCS = [
    "path/to/your.pdf",
    "https://example.com/article",
]
```

## Hiệu năng

- **Latency**: 2-4 giây/query
- **Accuracy**: >= 60-70% trên test set
- **Vector search**: <50ms với FAISS

## Kiến trúc

### Phase 1: Indexing (Offline)
1. **DocumentProcessor**: PDF/URL → raw text
2. **TextChunker**: Sliding window chunking với overlap
3. **Embedder**: Text → vector (384 dim)
4. **VectorDatabase**: FAISS IndexFlatIP

### Phase 2: Query (Online)
1. Embed query → vector
2. FAISS search top-k chunks (cosine similarity)
3. Format context từ retrieved chunks
4. LLM generate answer dựa trên context

## Module chi tiết

### document_processor.py
- `DocumentProcessor`: Đọc PDF (PyMuPDF), URL (requests + BeautifulSoup), raw text
- `TextChunker`: Sliding window với overlap để bảo toàn ngữ cảnh

### vector_database.py
- `Embedder`: Sentence Transformers (paraphrase-multilingual-MiniLM-L12-v2)
- `VectorDatabase`: FAISS IndexFlatIP, cosine similarity search, MMR reranking

### rag_pipeline.py
- `LLMGenerator`: Gọi Groq/Gemini/Claude/OpenAI/Ollama
- `RAGPipeline`: Orchestrator kết nối toàn bộ luồng
- `RAGEvaluator`: Đánh giá accuracy (keyword + semantic score)

## Test

Chạy với test cases:
```python
test_cases = [
    {
        "question": "RAG viết tắt của gì?",
        "expected": "RAG là viết tắt của Retrieval-Augmented Generation",
    },
]

evaluator = RAGEvaluator(pipeline=pipeline, embedder=pipeline.embedder)
summary = evaluator.evaluate(test_cases)
```

## License

MIT

*This project has been created as part of the 42 curriculum by azgor.*

# RAG Against the Machine

## Description

**RAG Against the Machine** is a Retrieval-Augmented Generation (`RAG`) system built in Python that indexes local source code and Markdown documentation, retrieves relevant passages using lexical ranking (`BM25`), and generates grounded answers using a causal language model (`Qwen/Qwen3-0.6B` by default).

The goal of the project is to answer questions strictly from a project's local knowledge base (`data/raw`) while reducing unsupported hallucinations by instructing the model to rely only on retrieved context and state when the answer is not present.

---

## Instructions

The project uses `uv` for dependency management and script execution via the provided `Makefile`:

### Installation

1. Clone the repository and navigate to its root directory:
```bash
git clone <repository-url>
cd <repository-directory>

```


2. Install dependencies and sync the environment using `uv`:
```bash
make install

```


*(Runs `uv sync`.)*

### Execution & Development

Place source documents under `data/raw/`. You can run the application and common workflows through the `Makefile`:

* **Run the CLI (`src` module):**
```bash
make run ARGS="index --max_chunk_size 1000"

```


*(Runs `uv run python -m src $(ARGS)`.)*
* **Debug with `pdb`:**
```bash
make debug ARGS="..."

```


*(Runs `uv run python -m pdb -m src $(ARGS)`.)*
* **Lint & type-check:**
```bash
make lint          # flake8 + mypy with strict function typing checks
make lint-strict   # flake8 + mypy --strict

```


* **Run end-to-end test & evaluation pipeline:**
```bash
make test

```


*(Clears `data/processed`, indexes with `--max_chunk_size 1000`, runs `search` and `answer` queries, evaluates datasets with `search_dataset` / `evaluate`, and runs `./moulinette-ubuntu evaluate-student-search-results`.)*
* **Clean caches:**
```bash
make clean

```


*(Removes `__pycache__` outside `./src` along with `.mypy_cache` and `.flake8_cache`.)*

---

## System Architecture

The pipeline centers on the `RAG` class and coordinates document discovery, chunking, lexical indexing/retrieval, and grounded text generation:

1. **Directory Flattening & Validation (`RAG.flatten_dir`)**: Recursively traverses `data/raw` (`rglob("*")`), filters out non-files, and verifies readability as UTF-8 text via `TextLoader(file, encoding="utf-8").load()` before keeping paths.
2. **Document Splitting (`RAG.file_splitter`)**: Selects a language-aware `RecursiveCharacterTextSplitter` based on file extension (`.py` or `.md`) with `add_start_index=True`.
3. **Structured Chunk Modeling (`MinimalSource` & `Index`)**: Converts split LangChain `Document` objects via `MinimalSource.from_document(doc)` and stores chunk metadata (`file_path`, `first_character_index`, `last_character_index`, `chunk`) alongside `max_chunk_size` inside an `Index` object.
4. **Indexing & Persistence (`RAG.index` & `RAG.__init__`)**: Extracts chunk strings into a `corpus`, tokenizes with `bm25s.tokenize`, indexes with `bm25s.BM25(k1=2.0, b=0.75)`, saves the retriever state to `data/processed`, and writes `data/processed/index.json`. On subsequent runs, `__init__` reloads `index.json` and `BM25.load(...)`.
5. **Retrieval (`RAG.retrieve`)**: Tokenizes the incoming query with `bm25s.tokenize(query)` and queries `self.retriever.retrieve(query_tokens, k=k)`, returning `(docs, scores)`.
6. **Generation (`RAG.answer`)**: Lazily initializes the tokenizer and causal LM (`init_model`), formats retrieved chunks with file path and character span coordinates into a strict context prompt, applies the chat template with `enable_thinking=False`, and generates a deterministic response (`do_sample=False`, `max_new_tokens=512`).

---

## Chunking Strategy

Segmentation is handled in `RAG.file_splitter(path, max_chunk_size)` using LangChain's `RecursiveCharacterTextSplitter` with `add_start_index=True` so character offsets are tracked on split documents:

* **Python files (`.py`)**: Uses `RecursiveCharacterTextSplitter.from_language(language=Language.PYTHON, chunk_size=max_chunk_size, chunk_overlap=100, add_start_index=True)`. A `100`-character overlap preserves surrounding function/class context across chunk boundaries.
* **Markdown files (`.md`)**: Uses `RecursiveCharacterTextSplitter.from_language(language=Language.MARKDOWN, chunk_size=max_chunk_size, chunk_overlap=50, add_start_index=True)`. A `50`-character overlap maintains continuity across headings and sections while keeping chunks compact.
* **Other file types**: Any extension other than `.py` or `.md` returns `None` and is skipped during indexing.

Chunk size is controlled dynamically via `max_chunk_size` and recorded in `Index.max_chunk_size` so re-indexing triggers when the requested chunk size changes.

---

## Retrieval Method

Retrieval uses **BM25** (`Okapi BM25` variant) implemented via the `bm25s` library:

* **Parameters**: Configured with `k1 = 2.0` (term frequency saturation) and `b = 0.75` (document length normalization).
* **Tokenization & Indexing**: During `index()`, chunk texts are tokenized with `bm25s.tokenize(corpus)` and indexed via `BM25.index(corpus_tokens)`. During `retrieve()`, the query is tokenized with `bm25s.tokenize(query)`.
* **Ranking & Top-`k` Selection**: `self.retriever.retrieve(query_tokens, k=k)` scores candidate chunks against the tokenized query and returns the top `k` matching items (`docs`) and their corresponding relevance scores (`scores`).

---

## Performance Analysis

No benchmark results or `Recall@k` scores are hardcoded in the source code. To evaluate retrieval and end-to-end latency on your dataset:

* **Recall@k**: Measure the fraction of evaluation queries where at least one ground-truth source chunk appears within the top `k` results returned by `rag.retrieve(query, k)` across different `k` values (such as `k=1`, `k=3`, `k=5`) and `max_chunk_size` settings.
* **System Performance**: Track wall-clock time across three stages:
1. *Indexing time*: File loading, splitting, `bm25s` tokenization/indexing, and disk serialization.
2. *Retrieval time*: Query tokenization and `BM25.retrieve` lookup (typically fast in-memory lexical scoring).
3. *Generation time*: Model loading (`init_model` on first `answer()` call) and token generation (`max_new_tokens=512`, `do_sample=False`) on CPU or GPU (`device_map="auto"`).



---

## Design Decisions

* **Lexical Retrieval (`bm25s`) Over Dense Embeddings**: Exact identifier, symbol, and keyword matches are frequent in source code (`.py`) and technical docs (`.md`). `BM25` with `k1=2.0` and `b=0.75` provides fast, deterministic lexical ranking without requiring an embedding model or vector database.
* **Lazy Model Initialization**: `init_model()` is deferred until `answer()` is called (when `self.model` or `self.tokenizer` is `None`), avoiding unnecessary model weights download/allocation when only indexing or retrieval is tested.
* **Deterministic & Non-Thinking Generation**: `answer()` sets `do_sample=False` and `enable_thinking=False` in `apply_chat_template`, paired with a system and user instruction restricting answers to the provided context (`"If the context does not contain the answer, say you do not know."`).
* **Source Provenance Metadata**: Each retrieved chunk retains `file_path`, `first_character_index`, and `last_character_index` in the prompt context so answers can be traced back to exact locations in `data/raw`.

---

## Challenges Faced

* **Index Persistence & File Creation**: `open("data/processed/index.json", "x")` uses exclusive creation mode, which raises `FileExistsError` if `index.json` already exists, and expects `data/processed` to exist when saving. Ensuring a clean/absent `index.json` or creating `data/processed` (`mkdir(parents=True, exist_ok=True)`) avoids runtime file errors during re-indexing.
* **Corpus vs. Source Object Alignment**: `bm25s` indexes tokenized text while `RAG` tracks structured `MinimalSource` / `Index` records. Saving `corpus` alongside `BM25.save(...)` and reassigning `self.retriever.corpus = self._index.chunks` on reload keeps retrieved items aligned with metadata.
* **Filtering Unreadable or Unsupported Files**: `data/raw` may contain binary files, non-UTF-8 files, or non-`.py`/`.md` files. Combining UTF-8 `TextLoader` validation in `flatten_dir` with extension filtering in `file_splitter` prevents crashes on unreadable files.

---

## Example Usage

```python
from pathlib import Path
from rag import RAG  # Adjust import path to match your package structure

# Initialize RAG (loads existing index from data/processed if present)
rag = RAG(model_name="Qwen/Qwen3-0.6B")

# Build or refresh the index from files under data/raw/
Path("data/processed").mkdir(parents=True, exist_ok=True)
rag.index(max_chunk_size=800)

# Retrieve top-3 chunks and scores directly
docs, scores = rag.retrieve("How does file_splitter handle markdown files?", k=3)
for doc, score in zip(docs[0], scores[0]):
    print(f"[{score:.4f}] {doc.file_path} ({doc.first_character_index}-{doc.last_character_index})")

# Generate a context-grounded answer
response = rag.answer("Which splitter is used for Python files and what is the chunk overlap?", k=5)
print(response)

```

---

## Resources

### References & Documentation

* Robertson, S., & Zaragoza, H. (2009). *The Probabilistic Relevance Framework: BM25 and Beyond*. Foundations and Trends in Information Retrieval.
* `bm25s` documentation and repository: fast BM25 implementation in Python (`tokenize`, `BM25.index`, `BM25.retrieve`, `BM25.save`, `BM25.load`).
* LangChain documentation (`RecursiveCharacterTextSplitter`, `Language`, `TextLoader`).
* Hugging Face `transformers` and Qwen3 model documentation (`AutoTokenizer`, `AutoModelForCausalLM`, `Qwen/Qwen3-0.6B`).

### AI Usage

* **Codebase / Pipeline Context**: Used to structure and document the existing `RAG` pipeline (`flatten_dir`, `file_splitter`, `index`, `retrieve`, and `answer`).
* **Documentation Drafting**: Used to draft, organize, and format sections of this `README.md` (architecture overview, chunking/retrieval explanations, design choices, and example snippets), which should be reviewed and updated with actual `Recall@k` and timing measurements from your evaluation runs.


import json
from pathlib import Path
from typing import Any
from langchain_community.document_loaders import TextLoader
from bm25s import BM25, tokenize
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BatchEncoding,
    TokenizersBackend,
    SentencePieceBackend
    )
from .models import MinimalSource, Index


class RAG:
    def __init__(self, model_name: str = "Qwen/Qwen3-0.6B"):
        self.retriever: BM25 | None = None
        self._index: Index | None = None
        self.tokenizer: (
            TokenizersBackend | SentencePieceBackend | None
            ) = None
        self.model_name = model_name
        self.model: Any = None
        index_dir = Path("data/processed")
        if index_dir.is_dir():
            index_path = index_dir / "index.json"
            with index_path.open("r") as f:
                contents = f.read()
            self._index = Index.from_dict(json.loads(contents))
            self.retriever = BM25.load(
                save_dir=str(index_dir),
                k1=2.0,
                b=0.75,
            )
            assert self._index is not None, "failed to parse Index"
            self.retriever.corpus = self._index.chunks

    def init_model(self) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            device_map="auto",
        )

    def index(self, max_chunk_size: int) -> None:
        index_dir = Path("data/processed")
        paths = RAG.flatten_dir("data/raw")
        if (not self.retriever
                or not self._index
                or self._index.max_chunk_size != max_chunk_size):
            _index = []
            for file in paths:
                docs = TextLoader(file, encoding="utf-8").load()
                splitter = RAG.file_splitter(file, max_chunk_size)
                if splitter:
                    for doc in splitter.split_documents(docs):
                        source = MinimalSource.from_document(doc)
                        if source:
                            _index.append(source)
            corpus = [source.chunk for source in _index]
            corpus_tokens = tokenize(corpus)
            self.retriever = BM25(corpus=_index, k1=2.0, b=0.75)
            self.retriever.index(corpus_tokens)
            self.retriever.save(save_dir=str(index_dir), corpus=corpus)
            self._index = Index.from_dict({
                "max_chunk_size": max_chunk_size,
                "chunks": _index,
            })
            assert self._index is not None, "failed to parse Index"
            with open("data/processed/index.json", "w") as handle:
                json.dump(self._index.to_dict(), handle, indent=4)

    def retrieve(
            self,
            query: str,
            k: int) -> tuple[list[list[MinimalSource]], list[list[float]]]:
        query_tokens = tokenize(query)
        assert self.retriever is not None, "failed to initialize retriever"
        docs, scores = self.retriever.retrieve(query_tokens, k=k)
        return (docs, scores)

    def answer(
            self,
            query: str,
            k: int = 5,
            sources: list[list[MinimalSource]] | None = None) -> str:
        if not self.model or not self.tokenizer:
            self.init_model()
        if not sources:
            sources, _ = self.retrieve(query, k)
        context = "\n\n".join(
            f"{doc.file_path}:"
            f"{doc.first_character_index}-"
            f"{doc.last_character_index}"
            f"{doc.chunk}"
            for doc in sources[0]
        )
        prompt = (
            "Answer the question using only the context below.\n"
            "If the context does not contain the answer, "
            "say you do not know.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {query}\n"
            "Answer:"
        )
        messages = [
            {
                "role": "system",
                "content": "Answer using only the provided context.",
            },
            {"role": "user", "content": prompt},
        ]
        assert self.tokenizer is not None, "failed to initialize tokenizer"
        assert self.model is not None, "failed to initialize model"
        inputs_batch = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
            enable_thinking=False,
        )
        assert isinstance(inputs_batch, BatchEncoding), (
            "failed to create inputs BatchEncoding"
        )
        inputs = inputs_batch.to(self.model.device)
        input_ids = inputs["input_ids"]
        output = self.model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=False,
        )
        new_tokens = output[0, input_ids.shape[-1]:]
        text = self.tokenizer.decode(
            new_tokens,
            skip_special_tokens=True,
        )
        if not isinstance(text, str):
            return str(text)
        return text

    @staticmethod
    def flatten_dir(path: str) -> list[Path]:
        raw_dir = Path(path)
        paths = []
        for file in raw_dir.rglob("*"):
            if not file.is_file():
                continue
            try:
                TextLoader(file, encoding="utf-8").load()
            except (OSError, UnicodeDecodeError, RuntimeError):
                continue
            paths.append(file)
        return paths

    @staticmethod
    def file_splitter(
            path: Path,
            max_chunk_size: int,
    ) -> RecursiveCharacterTextSplitter | None:
        suffix = path.suffix.lower()
        if suffix == ".py":
            return RecursiveCharacterTextSplitter.from_language(
                language=Language.PYTHON,
                chunk_size=max_chunk_size,
                chunk_overlap=100,
                add_start_index=True,
            )
        elif suffix == ".md":
            return RecursiveCharacterTextSplitter.from_language(
                language=Language.MARKDOWN,
                chunk_size=max_chunk_size,
                chunk_overlap=50,
                add_start_index=True,
            )
        return None

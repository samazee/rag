from bm25s import BM25, tokenize
from src.rag import RAG
from src.models import MinimalSource

if __name__ == "__main__":
    paths = RAG.flatten_dir("data/raw")
    if not self._index or self._index.max_chunk_size != max_chunk_size:
        _index = []
        for file in paths:
            docs = TextLoader(file, encoding="utf-8").load()
            splitter = RAG.file_splitter(file, max_chunk_size)
            if splitter:
                for doc in splitter.split_documents(docs):
                    source = MinimalSource.from_document(doc)
                    if source:
                        _index.append(source)

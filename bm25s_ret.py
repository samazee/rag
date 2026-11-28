from bm25s import BM25, tokenize
from langchain_community.document_loaders import TextLoader
from src.rag import RAG
from src.models import MinimalSource

if __name__ == "__main__":
    paths = RAG.flatten_dir("data/raw")
    _index = []
    for file in paths:
        docs = TextLoader(file, encoding="utf-8").load()
        splitter = RAG.file_splitter(file, 700)
        if splitter:
            for doc in splitter.split_documents(docs):
                source = MinimalSource.from_document(doc)
                if source:
                    _index.append(source)

    corpus = [source.chunk for source in _index]
    corpus_tokens = tokenize(corpus)
    retriever = BM25(corpus=_index)
    retriever.index(corpus_tokens)

    query = "What command can be used to evaluate the accuracy of a quantized model using lm_eval with vLLM?"
    query_tokens = tokenize(query)
    docs, scores = retriever.retrieve(query_tokens, k=2)
    print(docs, scores)
    print(f"Best result (score: {scores[0, 0]:.2f}): {docs[0, 0]}")

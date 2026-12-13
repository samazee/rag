from langchain_core.documents import Document
from typing import Any, TypeVar, cast
from pydantic import BaseModel, Field, ValidationError
import uuid

T = TypeVar("T", bound="Model")


class Model(BaseModel):
    @classmethod
    def from_dict(cls: type[T], data: dict[str, Any]) -> T | None:
        try:
            validated = cls.model_validate(data)
            assert isinstance(validated, cls), (
                    f"failed to validate {data} as {cls.__name__}")
            return validated
        except Exception:
            return None

    def to_dict(self) -> dict[str, Any]:
        dumped = self.model_dump()
        return cast(dict[str, Any], dumped)


class MinimalSource(Model):
    file_path: str
    first_character_index: int
    last_character_index: int
    chunk: str | None = None

    @classmethod
    def from_document(cls, doc: Document) -> "MinimalSource | None":
        data = {
            "file_path": doc.metadata["source"],
            "first_character_index": doc.metadata["start_index"],
            "last_character_index": (
                doc.metadata["start_index"] + len(doc.page_content)
            ),
            "chunk": doc.page_content,
        }
        return cls.from_dict(data)


class Index(Model):
    max_chunk_size: int = 0
    chunks: list[MinimalSource] = []

    def append(self, item: MinimalSource) -> None:
        self.chunks.append(item)


class UnansweredQuestion(Model):
    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str

    @classmethod
    def from_dict(
            cls, data: dict[str, Any]
    ) -> "AnsweredQuestion | UnansweredQuestion | None":
        answered = "answer" in data and "sources" in data
        if cls is UnansweredQuestion and answered:
            return AnsweredQuestion.from_dict(data)
        return super().from_dict(data)


class AnsweredQuestion(UnansweredQuestion):
    sources: list[MinimalSource]
    answer: str


class RagDataset(Model):
    rag_questions: list[AnsweredQuestion | UnansweredQuestion]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RagDataset | None":
        questions: list[UnansweredQuestion | AnsweredQuestion] = []
        try:
            for item in data["rag_questions"]:
                parsed = UnansweredQuestion.from_dict(item)
                if parsed is None:
                    return None
                questions.append(parsed)
        except (KeyError, TypeError):
            return None
        try:
            return cls(rag_questions=questions)
        except ValidationError:
            return None


class MinimalSearchResults(Model):
    question_id: str
    question: str
    retrieved_sources: list[MinimalSource]

    @classmethod
    def from_dict(
            cls, data: dict[str, Any]
    ) -> "MinimalAnswer | MinimalSearchResults | None":
        if cls is MinimalSearchResults and "answer" in data:
            return MinimalAnswer.from_dict(data)
        return super().from_dict(data)


class MinimalAnswer(MinimalSearchResults):
    answer: str


class StudentSearchResults(Model):
    search_results: list[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(Model):
    search_results: list[MinimalAnswer]
    k: int

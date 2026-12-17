"""Answer questions from the configured corpus."""

from app.rag.generator import Generator
from app.rag.retriever import Retriever
from app.rag.schemas import AskRequest, AskResponse, SourceRef
from app.vectorstore import RetrievedChunk


class RAGPipeline:
    def __init__(self, retriever: Retriever | None = None, generator: Generator | None = None):
        self.retriever = retriever or Retriever()
        self.generator = generator or Generator()

    def ask(self, request: AskRequest, *, previous_topic: str | None = None) -> AskResponse:
        chunks = self.retriever.retrieve(request.question, locale=request.locale)
        if previous_topic and (not chunks or chunks[0].score < 0.2):
            chunks = self.retriever.retrieve(
                f"{request.question} {previous_topic}", locale=request.locale,
            )
        answer, escalate = self.generator.generate(
            question=request.question, locale=request.locale, channel=request.channel,
            chunks=chunks, previous_topic=previous_topic,
        )
        return AskResponse(
            answer=answer, locale=request.locale, channel=request.channel,
            sources=[_to_source(chunk) for chunk in chunks], escalate=escalate,
        )


def _to_source(chunk: RetrievedChunk) -> SourceRef:
    return SourceRef(
        id=chunk.id,
        title=chunk.title,
        doc_type=chunk.doc_type,
        section=chunk.section,
        route=chunk.route,
        score=chunk.score,
    )


def get_pipeline() -> RAGPipeline:
    return RAGPipeline()


import logging
import re
import time
from datetime import datetime, timezone
from uuid import UUID
import sys

from sqlalchemy.orm import Session

from app.models.chat_conversation import ChatConversation
from app.models.chat_message import ChatMessage
from app.models.message_citation import MessageCitation

from app.services.llm_service import ollama_service
from app.services.pii_service import get_pii_service
from app.services.retrieval_service import (
    RetrievalResult,
    retrieval_service,
)


logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
logger.propagate = False

# Send chat performance logs directly to Docker stdout.
if not logger.handlers:
    chat_log_handler = logging.StreamHandler(sys.stdout)
    chat_log_handler.setLevel(logging.INFO)
    chat_log_handler.setFormatter(
        logging.Formatter(
            "%(asctime)s %(levelname)s %(name)s: %(message)s"
        )
    )
    logger.addHandler(chat_log_handler)


class ChatService:
    """
    Coordinate document retrieval, AI response generation, and persistence.

    Normal questions use BGE-M3 and Qdrant hybrid retrieval.

    Document-wide questions process every available chunk. Character-based
    batching reduces unnecessary Ollama calls without silently dropping
    document content.

    PII protection:
    - Sanitize user questions before retrieval and persistence.
    - Sanitize retrieved document content before LLM processing.
    - Sanitize filenames before LLM processing and citation delivery.
    - Sanitize generated answers before persistence or delivery.
    - Never stream raw LLM output to the frontend.

    Performance monitoring:
    - Measure question sanitization.
    - Measure retrieval.
    - Measure source preparation and document batching.
    - Measure extraction and compression requests.
    - Measure document-wide prompt preparation.
    - Measure first sanitized response chunk and stream sanitization.
    """

    # Keep each extraction prompt within a controlled context budget.
    DOCUMENT_BATCH_CHAR_LIMIT = 14000

    # Split exceptionally large chunks into smaller pieces.
    # Each piece keeps the same source number for citations.
    MAX_SOURCE_SEGMENT_CHARS = 12000

    # Keep intermediate model outputs concise.
    EXTRACTION_NUM_PREDICT = 350
    COMPRESSION_NUM_PREDICT = 350
    FINAL_DOCUMENT_NUM_PREDICT = 900
    NORMAL_ANSWER_NUM_PREDICT = 700

    # Patterns indicating a request for document-wide coverage.
    DOCUMENT_WIDE_PATTERNS = [
        r"\b(all|every|complete|entire|whole|comprehensive)\b.{0,60}"
        r"\b(topics?|chapters?|sections?|subjects?|concepts?|contents?)\b",

        r"\b(topics?|chapters?|sections?|subjects?|concepts?)\b.{0,60}"
        r"\b(covered|covers|included|discussed|mentioned|present)\b",

        r"\b(list|identify|extract|outline)\b.{0,50}"
        r"\b(all|every|complete|entire|main)\b.{0,40}"
        r"\b(topics?|chapters?|sections?|subjects?|concepts?)\b",

        r"\b(summarize|summary|overview|outline)\b.{0,50}"
        r"\b(entire|whole|complete|full|document|file)\b",

        r"\b(what|which)\b.{0,60}"
        r"\b(does this document cover|is covered in this document)\b",
    ]

    @staticmethod
    def _sanitize_text(text: str) -> str:
        """Sanitize text using the shared PII service."""

        if not isinstance(text, str) or not text:
            return text

        return get_pii_service().sanitize_text(text)

    @staticmethod
    def _sanitize_filename(filename: str) -> str:
        """
        Sanitize PII in a filename while preserving its final extension.

        Email addresses at the end of a filename stem can be missed when
        the filename extension or an underscore follows the email address.
        Separate the final extension and normalize filename separators
        before passing the stem to the shared PII service.
        """

        if not isinstance(filename, str) or not filename:
            return filename

        stem, separator, extension = filename.rpartition(".")

        if not separator:
            stem = filename
            extension = ""

        # Make an email followed by a filename suffix detectable, e.g.
        # user@example.com_document -> user@example.com _document.
        normalized_stem = re.sub(
            r"(\.[A-Za-z]{2,})(?=[_-])",
            r"\1 ",
            stem,
        )

        safe_stem = get_pii_service().sanitize_text(normalized_stem)

        if separator:
            return f"{safe_stem}.{extension}"

        return safe_stem

    def _is_document_wide_question(self, question: str) -> bool:
        """Determine whether the question requires complete coverage."""

        normalized_question = question.lower().strip()

        return any(
            re.search(pattern, normalized_question)
            for pattern in self.DOCUMENT_WIDE_PATTERNS
        )

    @staticmethod
    def _format_source(
        chunk: RetrievalResult,
        reference_number: int,
        content: str | None = None,
        segment_number: int | None = None,
    ) -> str:
        """Format sanitized source content while preserving references."""

        pii_service = get_pii_service()

        page_info = ""

        if chunk.page_start is not None:
            page_info = f"Pages: {chunk.page_start}"

            if (
                chunk.page_end is not None
                and chunk.page_end != chunk.page_start
            ):
                page_info += f"-{chunk.page_end}"

        segment_info = ""

        if segment_number is not None:
            segment_info = f"\nSegment: {segment_number}"

        # Sanitize retrieved content before including it in an LLM prompt.
        source_content = content if content is not None else chunk.text
        source_content = pii_service.sanitize_text(source_content)

        # Filenames can also contain personal information.
        safe_filename = ChatService._sanitize_filename(chunk.filename)

        return (
            f"[Source {reference_number}]\n"
            f"Document: {safe_filename}\n"
            f"{page_info}\n"
            f"Chunk index: {chunk.chunk_index}"
            f"{segment_info}\n"
            f"Content:\n{source_content}\n"
        )

    @staticmethod
    def _build_source_context(
        chunks: list[RetrievalResult],
    ) -> str:
        """Build a numbered context block and measure preparation time."""

        started_at = time.perf_counter()
        sections = []

        for index, chunk in enumerate(chunks, start=1):
            sections.append(
                ChatService._format_source(
                    chunk=chunk,
                    reference_number=index,
                )
            )

        context = "\n".join(sections)

        logger.info(
            "CHAT_PERF normal_source_preparation "
            "elapsed_ms=%.2f chunks=%s context_chars=%s",
            (time.perf_counter() - started_at) * 1000,
            len(chunks),
            len(context),
        )

        return context

    def _build_document_batches(
        self,
        chunks: list[RetrievalResult],
    ) -> list[str]:
        """
        Divide document content into character-bounded batches.

        No source text is intentionally discarded. Source references
        remain stable across all segments and batches.
        """

        started_at = time.perf_counter()

        batches: list[str] = []
        current_parts: list[str] = []
        current_size = 0
        total_segments = 0
        total_source_chars = 0

        for reference_number, chunk in enumerate(chunks, start=1):
            source_text = chunk.text
            total_source_chars += len(source_text)

            # Split a very large chunk while retaining its original citation.
            segments = [
                source_text[index:index + self.MAX_SOURCE_SEGMENT_CHARS]
                for index in range(
                    0,
                    len(source_text),
                    self.MAX_SOURCE_SEGMENT_CHARS,
                )
            ]

            if not segments:
                continue

            for segment_number, segment in enumerate(segments, start=1):
                total_segments += 1

                formatted_source = self._format_source(
                    chunk=chunk,
                    reference_number=reference_number,
                    content=segment,
                    segment_number=(
                        segment_number if len(segments) > 1 else None
                    ),
                )

                # Flush the current batch before exceeding the character limit.
                if (
                    current_parts
                    and current_size + len(formatted_source)
                    > self.DOCUMENT_BATCH_CHAR_LIMIT
                ):
                    batches.append("\n".join(current_parts))
                    current_parts = []
                    current_size = 0

                current_parts.append(formatted_source)
                current_size += len(formatted_source)

        if current_parts:
            batches.append("\n".join(current_parts))

        logger.info(
            "CHAT_PERF document_batch_preparation "
            "elapsed_ms=%.2f chunks=%s segments=%s batches=%s source_chars=%s",
            (time.perf_counter() - started_at) * 1000,
            len(chunks),
            total_segments,
            len(batches),
            total_source_chars,
        )

        return batches

    @staticmethod
    def _group_text_by_character_limit(
        items: list[str],
        character_limit: int,
    ) -> list[str]:
        """Group intermediate notes without exceeding a character budget."""

        groups: list[str] = []
        current_items: list[str] = []
        current_size = 0

        for item in items:
            item_size = len(item)

            if (
                current_items
                and current_size + item_size > character_limit
            ):
                groups.append("\n\n".join(current_items))
                current_items = []
                current_size = 0

            current_items.append(item)
            current_size += item_size

        if current_items:
            groups.append("\n\n".join(current_items))

        return groups

    def _compress_coverage_notes(
        self,
        question: str,
        coverage_notes: list[str],
    ) -> list[str]:
        """
        Hierarchically compress notes if the complete notes are too large.

        Source references must remain unchanged.
        """

        compression_started_at = time.perf_counter()

        compression_system_prompt = """
You are DocSpace, a document evidence compression assistant.

Compress the supplied document coverage notes while preserving:
1. Every distinct topic and meaningful subtopic.
2. Important technical names and terminology.
3. Every source reference exactly as written, such as [1] or [12].
4. Any distinctions between similar but different concepts.

Do not invent information.
Do not remove source references.
Do not add analysis narration or progress updates.
Return concise, structured evidence notes only.
"""

        current_notes = coverage_notes
        compression_round = 0
        total_compression_calls = 0

        while (
            len("\n\n".join(current_notes))
            > self.DOCUMENT_BATCH_CHAR_LIMIT
        ):
            compression_round += 1

            if compression_round > 5:
                raise RuntimeError(
                    "Document coverage notes remain too large after "
                    "multiple compression rounds."
                )

            groups = self._group_text_by_character_limit(
                current_notes,
                self.DOCUMENT_BATCH_CHAR_LIMIT,
            )

            compressed_notes = []

            for group_index, group in enumerate(groups, start=1):
                prompt = f"""
USER QUESTION:
{question}

COMPRESSION ROUND:
{compression_round}

NOTE GROUP:
{group_index} of {len(groups)}

DOCUMENT COVERAGE NOTES:
{group}

Preserve all distinct findings and source references.
Return compact evidence notes, not a final conversational answer.
"""

                call_started_at = time.perf_counter()

                compressed = ollama_service.generate_response(
                    system_prompt=compression_system_prompt,
                    user_prompt=prompt,
                    num_predict=self.COMPRESSION_NUM_PREDICT,
                )

                total_compression_calls += 1

                logger.info(
                    "CHAT_PERF document_compression "
                    "round=%s group=%s total_groups=%s elapsed_ms=%.2f "
                    "input_chars=%s output_chars=%s",
                    compression_round,
                    group_index,
                    len(groups),
                    (time.perf_counter() - call_started_at) * 1000,
                    len(group),
                    len(compressed or ""),
                )

                compressed_notes.append(
                    f"COMPRESSED EVIDENCE GROUP {group_index}:\n"
                    f"{compressed}"
                )

            current_notes = compressed_notes

        logger.info(
            "CHAT_PERF document_compression_total "
            "elapsed_ms=%.2f calls=%s rounds=%s",
            (time.perf_counter() - compression_started_at) * 1000,
            total_compression_calls,
            compression_round,
        )

        return current_notes

    def _generate_document_wide_answer(
        self,
        question: str,
        chunks: list[RetrievalResult],
    ) -> str:
        """
        Analyze every retrieved chunk and consolidate its findings.

        All chunks are included in extraction batches. Original source
        numbers remain stable across extraction and consolidation.
        """

        document_batches = self._build_document_batches(chunks)

        if not document_batches:
            return (
                "I couldn't find readable content in the selected "
                "document scope."
            )

        extraction_system_prompt = """
You are DocSpace, a professional document analysis assistant.

Extract evidence from the supplied document excerpts.

Rules:
1. Use only information present in the supplied excerpts.
2. Identify distinct topics, chapters, subjects, concepts and subtopics.
3. Preserve meaningful technical names and terminology.
4. Do not invent missing topics or add generic subjects.
5. Keep source reference numbers exactly as provided, such as [1] or [4].
6. Include source references beside the findings they support.
7. Avoid repeating the question.
8. Do not provide analysis narration or progress updates.
9. Return concise, structured coverage notes.
"""

        coverage_notes = []
        total_batches = len(document_batches)

        # First pass: extract evidence from every document batch.
        for batch_index, batch_context in enumerate(
            document_batches,
            start=1,
        ):
            batch_prompt = f"""
USER REQUEST:
{question}

DOCUMENT BATCH:
{batch_index} of {total_batches}

DOCUMENT EXCERPTS:
{batch_context}

Extract the distinct information supported by these excerpts.
Preserve every source reference exactly.
Do not add information from outside the excerpts.
"""

            batch_started_at = time.perf_counter()

            notes = ollama_service.generate_response(
                system_prompt=extraction_system_prompt,
                user_prompt=batch_prompt,
                num_predict=self.EXTRACTION_NUM_PREDICT,
            )

            logger.info(
                "CHAT_PERF legacy_document_extraction "
                "batch=%s total_batches=%s elapsed_ms=%.2f "
                "prompt_chars=%s output_chars=%s",
                batch_index,
                total_batches,
                (time.perf_counter() - batch_started_at) * 1000,
                len(batch_prompt),
                len(notes or ""),
            )

            coverage_notes.append(
                f"DOCUMENT COVERAGE BATCH {batch_index}:\n{notes}"
            )

            logger.info(
                "Completed document analysis batch %s of %s.",
                batch_index,
                total_batches,
            )

        # Second pass: compress notes only when necessary.
        coverage_notes = self._compress_coverage_notes(
            question=question,
            coverage_notes=coverage_notes,
        )

        final_system_prompt = """
You are DocSpace, a professional AI assistant for document understanding.

Produce a clear, comprehensive and well-organized final answer.

Rules:
1. Answer the user's actual question directly.
2. Use only the supplied document-derived evidence notes.
3. Consolidate duplicate topics without losing meaningful distinctions.
4. Organize topics into logical groups or chapters where evidence supports it.
5. Include useful subtopics and technical concepts.
6. Preserve important terminology from the source documents.
7. Cite supporting source numbers using the exact [number] format.
8. Only use source numbers present in the supplied notes.
9. Do not invent information or unsupported chapter structures.
10. Do not include internal reasoning, analysis narration or progress updates.
11. Return only the final answer in professional language.
"""

        notes_context = "\n\n".join(coverage_notes)

        final_prompt = f"""
USER QUESTION:
{question}

DOCUMENT SCOPE:
All {len(chunks)} retrieved document chunks were processed.
They were examined in {total_batches} extraction batches.

DOCUMENT-DERIVED EVIDENCE:
{notes_context}

Prepare one consolidated answer.
Avoid duplicate topics while preserving meaningful subtopics.
Cite the evidence beside the relevant findings.
Do not claim details that are not supported by the evidence.
"""

        return ollama_service.generate_response(
            system_prompt=final_system_prompt,
            user_prompt=final_prompt,
            num_predict=self.FINAL_DOCUMENT_NUM_PREDICT,
        )

    def _generate_normal_answer(
        self,
        question: str,
        chunks: list[RetrievalResult],
    ) -> str:
        """Generate a grounded answer using normal hybrid retrieval."""

        system_prompt = """
You are DocSpace, a professional AI assistant that answers questions
using the user's document library.

Follow these rules:
1. Answer using only the supplied document context.
2. Do not invent facts or use unsupported external knowledge.
3. Cite supporting sources using their reference numbers, such as [1].
4. Only cite reference numbers present in the supplied context.
5. If the context is insufficient, clearly explain what is missing.
6. Give a direct, helpful and appropriately detailed answer.
7. Use headings and bullet points when they improve readability.
8. Do not pretend to have read documents that were not supplied.
9. Do not reveal internal reasoning or progress narration.
10. Return only the final answer to the user.
"""

        document_context = self._build_source_context(chunks)

        user_prompt = f"""
Answer the user's question using the document context below.

DOCUMENT CONTEXT:
{document_context}

USER QUESTION:
{question}

Provide a clear answer and cite supporting statements using the
source reference numbers. If the evidence is insufficient, say so.
"""

        return ollama_service.generate_response(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            num_predict=self.NORMAL_ANSWER_NUM_PREDICT,
        )

    def send_message(
        self,
        db: Session,
        conversation: ChatConversation,
        user_id: UUID,
        question: str,
        workspace_id: UUID | None = None,
        limit: int = 5,
    ) -> tuple[ChatMessage, ChatMessage, list[RetrievalResult]]:
        """Retrieve evidence, generate an answer, and save the messages."""

        if not isinstance(question, str):
            raise ValueError("Question must be text.")

        # Sanitize before classification, retrieval and persistence.
        question = self._sanitize_text(question.strip())

        if not question:
            raise ValueError("Question cannot be empty.")

        # A conversation is private to its owner.
        if conversation.user_id != user_id:
            raise PermissionError(
                "You cannot access this conversation."
            )

        document_wide = self._is_document_wide_question(question)

        if document_wide:
            logger.info(
                "Using complete document retrieval for conversation %s.",
                conversation.id,
            )

            retrieved_chunks = (
                retrieval_service.retrieve_document_chunks(
                    db=db,
                    user_id=user_id,
                    document_id=conversation.document_id,
                    workspace_id=workspace_id,
                )
            )

        else:
            retrieved_chunks = retrieval_service.retrieve(
                db=db,
                question=question,
                user_id=user_id,
                document_id=conversation.document_id,
                workspace_id=workspace_id,
                limit=limit,
            )

        if not retrieved_chunks:
            answer = (
                "I couldn't find any ready document content in the "
                "selected document scope to answer your question. "
                "Please check that the document has finished processing."
            )

        elif document_wide:
            answer = self._generate_document_wide_answer(
                question=question,
                chunks=retrieved_chunks,
            )

        else:
            answer = self._generate_normal_answer(
                question=question,
                chunks=retrieved_chunks,
            )

        # Sanitize generated output before database persistence.
        answer = self._sanitize_text(answer)

        user_message = ChatMessage(
            conversation_id=conversation.id,
            role="user",
            content=question,
        )

        assistant_message = ChatMessage(
            conversation_id=conversation.id,
            role="assistant",
            content=answer,
        )

        try:
            db.add(user_message)
            db.add(assistant_message)

            # Flush to generate message IDs before creating citations.
            db.flush()

            cited_chunk_ids = set()

            for chunk in retrieved_chunks:
                if chunk.chunk_id in cited_chunk_ids:
                    continue

                cited_chunk_ids.add(chunk.chunk_id)

                db.add(
                    MessageCitation(
                        message_id=assistant_message.id,
                        chunk_id=chunk.chunk_id,
                    )
                )

            conversation.updated_at = datetime.now(timezone.utc)

            db.commit()

            db.refresh(user_message)
            db.refresh(assistant_message)

            return (
                user_message,
                assistant_message,
                retrieved_chunks,
            )

        except Exception:
            db.rollback()

            logger.exception(
                "Failed to save chat messages and citations."
            )
            raise

    @staticmethod
    def _iter_sanitized_stream_chunks(tokens):
        """
        Buffer provider output until a sentence boundary is available.

        Sanitize the complete sentence before releasing any part of it.
        Then split the sanitized sentence into word-sized chunks so the
        frontend can progressively display the response.

        Never release unsanitized provider output.
        """

        buffer = ""
        sanitize_calls = 0
        sanitize_seconds = 0.0
        sanitized_chars = 0
        emitted_chunks = 0

        # A boundary requires punctuation followed by whitespace, or a
        # paragraph break. This avoids splitting email addresses at dots.
        boundary_pattern = re.compile(
            r"""(?<=[.!?])["')\]]*\s+|\n{2,}"""
        )

        def split_into_word_chunks(safe_text):
            """
            Yield word-sized pieces without changing the original text.

            Whitespace before the first word and between words is retained.
            The final piece also retains any trailing whitespace.
            """

            nonlocal emitted_chunks

            if not safe_text:
                return

            word_matches = list(re.finditer(r"\S+", safe_text))

            # Preserve whitespace-only text rather than dropping it.
            if not word_matches:
                emitted_chunks += 1
                yield safe_text
                return

            for index, match in enumerate(word_matches):
                # Keep leading whitespace with the first word.
                chunk_start = 0 if index == 0 else match.start()

                # Keep whitespace between words with the preceding word.
                if index + 1 < len(word_matches):
                    chunk_end = word_matches[index + 1].start()
                else:
                    chunk_end = len(safe_text)

                chunk = safe_text[chunk_start:chunk_end]

                if chunk:
                    emitted_chunks += 1
                    yield chunk

        def sanitize_and_split(raw_text):
            nonlocal sanitize_calls
            nonlocal sanitize_seconds
            nonlocal sanitized_chars

            started_at = time.perf_counter()

            # Sanitize the complete sentence before splitting it.
            safe_text = ChatService._sanitize_text(raw_text)

            sanitize_seconds += time.perf_counter() - started_at
            sanitize_calls += 1

            if safe_text:
                sanitized_chars += len(safe_text)

            yield from split_into_word_chunks(safe_text)

        try:
            for token in tokens:
                if not token:
                    continue

                buffer += token

                while True:
                    boundary = boundary_pattern.search(buffer)

                    if boundary is None:
                        break

                    raw_sentence = buffer[:boundary.end()]
                    buffer = buffer[boundary.end():]

                    # Only sanitized word-sized chunks are yielded.
                    yield from sanitize_and_split(raw_sentence)

            # Sanitize the remaining incomplete sentence before releasing it.
            if buffer:
                yield from sanitize_and_split(buffer)

        finally:
            logger.info(
                "CHAT_PERF stream_sanitization "
                "calls=%s elapsed_ms=%.2f sanitized_chars=%s "
                "emitted_chunks=%s",
                sanitize_calls,
                sanitize_seconds * 1000,
                sanitized_chars,
                emitted_chunks,
            )

    def stream_message(
        self,
        conversation_id: UUID,
        user_id: UUID,
        question: str,
        workspace_id: UUID | None = None,
        limit: int = 5,
    ):
        """
        Stream a chat turn as (event_name, JSON-ready payload) pairs.

        The user question is sanitized before it is persisted.

        Provider output is buffered and sanitized before delivery.
        This intentionally prevents raw PII from leaking through
        partially generated tokens.
        """

        print(
            "CHAT_PERF_DIAGNOSTIC: stream_message entered",
            flush=True,
        )

        from app.db.session import SessionLocal

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty.")

        # Sanitize before persistence, classification and retrieval.
        sanitize_started_at = time.perf_counter()
        question = self._sanitize_text(question.strip())

        logger.info(
            "CHAT_PERF question_sanitization elapsed_ms=%.2f question_chars=%s",
            (time.perf_counter() - sanitize_started_at) * 1000,
            len(question),
        )

        if not question:
            raise ValueError("Question cannot be empty.")

        # Persist the sanitized question first.
        with SessionLocal() as db:
            conversation = (
                db.query(ChatConversation)
                .filter(
                    ChatConversation.id == conversation_id,
                    ChatConversation.user_id == user_id,
                )
                .first()
            )

            if conversation is None:
                raise PermissionError("Conversation not found.")

            document_id = conversation.document_id

            user_message = ChatMessage(
                conversation_id=conversation_id,
                role="user",
                content=question,
            )

            db.add(user_message)
            conversation.updated_at = datetime.now(timezone.utc)
            db.commit()
            db.refresh(user_message)

            user_payload = {
                "id": str(user_message.id),
                "conversation_id": str(user_message.conversation_id),
                "role": user_message.role,
                "content": user_message.content,
                "created_at": user_message.created_at.isoformat(),
                "citations": [],
            }

        yield "start", {"user_message": user_payload}

        yield "stage", {
            "stage": "retrieving",
            "message": "Searching your document library…",
        }

        document_wide = self._is_document_wide_question(question)

        retrieval_started_at = time.perf_counter()

        with SessionLocal() as db:
            if document_wide:
                retrieved_chunks = (
                    retrieval_service.retrieve_document_chunks(
                        db=db,
                        user_id=user_id,
                        document_id=document_id,
                        workspace_id=workspace_id,
                    )
                )
            else:
                retrieved_chunks = retrieval_service.retrieve(
                    db=db,
                    question=question,
                    user_id=user_id,
                    document_id=document_id,
                    workspace_id=workspace_id,
                    limit=limit,
                )

        logger.info(
            "CHAT_PERF retrieval elapsed_ms=%.2f document_wide=%s chunks=%s",
            (time.perf_counter() - retrieval_started_at) * 1000,
            document_wide,
            len(retrieved_chunks),
        )

        yield "stage", {
            "stage": "sources",
            "message": (
                f"Found {len(retrieved_chunks)} relevant source chunks."
            ),
            "source_count": len(retrieved_chunks),
        }

        if not retrieved_chunks:
            answer = (
                "I couldn't find any ready document content in the "
                "selected document scope to answer your question. "
                "Please check that the document has finished processing."
            )

            tokens = (answer,)

        elif document_wide:
            yield "stage", {
                "stage": "analyzing",
                "message": (
                    f"Analyzing all {len(retrieved_chunks)} document chunks. "
                    "This may take a little longer…"
                ),
                "source_count": len(retrieved_chunks),
            }

            # Preserve the existing document-wide analysis workflow.
            prompt_started_at = time.perf_counter()

            final_answer_prompt = self._build_document_wide_final_prompts(
                question,
                retrieved_chunks,
            )

            logger.info(
                "CHAT_PERF document_wide_prompt_preparation "
                "elapsed_ms=%.2f chunks=%s",
                (time.perf_counter() - prompt_started_at) * 1000,
                len(retrieved_chunks),
            )

            yield "stage", {
                "stage": "generating",
                "message": "Writing the consolidated answer…",
            }

            tokens = ollama_service.stream_response(
                system_prompt=final_answer_prompt[0],
                user_prompt=final_answer_prompt[1],
                num_predict=self.FINAL_DOCUMENT_NUM_PREDICT,
            )

        else:
            system_prompt = """
You are DocSpace, a professional AI assistant that answers questions
using the user's document library. Answer only from the supplied context.
Do not invent facts. Cite supporting sources as [1], [2], etc., and only
use reference numbers present in the context. If evidence is insufficient,
say so clearly. Return only the final answer.
"""

            source_context = self._build_source_context(retrieved_chunks)

            user_prompt = f"""
DOCUMENT CONTEXT:
{source_context}

USER QUESTION:
{question}

Answer clearly and cite supporting statements using the source numbers.
"""

            yield "stage", {
                "stage": "generating",
                "message": "Generating an answer from your sources…",
            }

            tokens = ollama_service.stream_response(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                num_predict=self.NORMAL_ANSWER_NUM_PREDICT,
            )

        # ---------------------------------------------------------
        # PII-SAFE PROGRESSIVE STREAMING
        #
        # Never send raw provider tokens to the frontend.
        # Sanitize complete sentences before releasing their words.
        # Persist exactly the sanitized text that was streamed.
        # ---------------------------------------------------------

        answer_parts = []
        stream_started_at = time.perf_counter()
        first_chunk_logged = False

        try:
            for safe_chunk in self._iter_sanitized_stream_chunks(tokens):
                if not first_chunk_logged:
                    logger.info(
                        "CHAT_PERF first_safe_chunk elapsed_ms=%.2f",
                        (time.perf_counter() - stream_started_at) * 1000,
                    )
                    first_chunk_logged = True

                answer_parts.append(safe_chunk)

                # Only sanitized content reaches the frontend.
                yield "token", {"text": safe_chunk}

        finally:
            logger.info(
                "CHAT_PERF answer_stream elapsed_ms=%.2f",
                (time.perf_counter() - stream_started_at) * 1000,
            )

            # Close the provider stream and release its connection.
            close_stream = getattr(tokens, "close", None)

            if callable(close_stream):
                close_stream()

        answer = "".join(answer_parts)

        if not answer.strip():
            raise RuntimeError(
                "The AI provider returned an empty response "
                "or an empty response after sanitization."
            )

        yield "stage", {
            "stage": "finalizing",
            "message": "Saving your answer and source citations…",
        }

        # Persist final answer and source links atomically.
        with SessionLocal() as db:
            conversation = (
                db.query(ChatConversation)
                .filter(
                    ChatConversation.id == conversation_id,
                    ChatConversation.user_id == user_id,
                )
                .first()
            )

            if conversation is None:
                raise PermissionError("Conversation not found.")

            assistant_message = ChatMessage(
                conversation_id=conversation_id,
                role="assistant",
                content=answer,
            )

            db.add(assistant_message)
            db.flush()

            seen_ids = set()

            for chunk in retrieved_chunks:
                if chunk.chunk_id in seen_ids:
                    continue

                seen_ids.add(chunk.chunk_id)

                db.add(
                    MessageCitation(
                        message_id=assistant_message.id,
                        chunk_id=chunk.chunk_id,
                    )
                )

            conversation.updated_at = datetime.now(timezone.utc)
            db.commit()
            db.refresh(assistant_message)

            assistant_payload = {
                "id": str(assistant_message.id),
                "conversation_id": str(assistant_message.conversation_id),
                "role": assistant_message.role,
                "content": assistant_message.content,
                "created_at": assistant_message.created_at.isoformat(),
                "citations": [
                    {
                        "chunk_id": str(chunk.chunk_id),
                        "document_id": str(chunk.document_id),
                        "filename": self._sanitize_filename(chunk.filename),
                        "chunk_index": chunk.chunk_index,
                        "page_start": chunk.page_start,
                        "page_end": chunk.page_end,
                        "score": chunk.score,
                    }
                    for chunk in retrieved_chunks
                    if chunk.chunk_id in seen_ids
                ],
            }

        yield "complete", {
            "user_message": user_payload,
            "assistant_message": assistant_payload,
        }

    def _build_document_wide_final_prompts(
        self,
        question: str,
        chunks: list[RetrievalResult],
    ) -> tuple[str, str]:
        """
        Run document coverage analysis and prepare final synthesis.

        Retrieved document content is sanitized by _format_source().
        """

        document_batches = self._build_document_batches(chunks)

        if not document_batches:
            return (
                "You are DocSpace. Explain that no readable content was found.",
                question,
            )

        extraction_system_prompt = """
You are DocSpace, a professional document analysis assistant.
Extract concise evidence notes from the supplied excerpts. Use only
provided information, preserve source references exactly, do not invent
topics, and return structured coverage notes without narration.
"""

        notes = []

        for batch_index, batch in enumerate(
            document_batches,
            start=1,
        ):
            prompt = (
                f"USER REQUEST:\n{question}\n"
                f"DOCUMENT BATCH {batch_index} OF {len(document_batches)}:\n"
                f"{batch}\nExtract distinct supported findings and preserve "
                "all source references."
            )

            batch_started_at = time.perf_counter()

            extracted = ollama_service.generate_response(
                system_prompt=extraction_system_prompt,
                user_prompt=prompt,
                num_predict=self.EXTRACTION_NUM_PREDICT,
            )

            logger.info(
                "CHAT_PERF document_extraction "
                "batch=%s total_batches=%s elapsed_ms=%.2f "
                "prompt_chars=%s output_chars=%s",
                batch_index,
                len(document_batches),
                (time.perf_counter() - batch_started_at) * 1000,
                len(prompt),
                len(extracted or ""),
            )

            notes.append(
                f"DOCUMENT COVERAGE BATCH {batch_index}:\n{extracted}"
            )

        notes = self._compress_coverage_notes(question, notes)

        return (
            """
You are DocSpace, a professional document analysis assistant.
Answer directly and comprehensively using only supplied document-derived
evidence. Preserve meaningful distinctions and cite only source numbers
present in the notes. Do not invent facts or include internal reasoning.
Return only the final answer.
""",
            f"USER QUESTION:\n{question}\n\n"
            f"DOCUMENT-DERIVED EVIDENCE:\n{'\n\n'.join(notes)}\n\n"
            "Prepare one consolidated answer with source citations.",
        )


# Reuse one service instance throughout the application.
chat_service = ChatService()

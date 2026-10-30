"""Cliente unificado de alto nivel para layered-memory.

Encapsula la conexion a base de datos, embedders, busqueda vectorial e
hibrida, transiciones de capas y gestion de sesiones en una interfaz orientada
a objetos, limpia y lista para usar como libreria externa o en bots.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager, suppress
from types import TracebackType
from typing import Any, Literal

from sqlalchemy import Engine
from sqlalchemy.orm import Session, sessionmaker

from layered_memory.agents.handoff import HandoffQueue
from layered_memory.agents.record import HandoffRecord
from layered_memory.config import Settings
from layered_memory.domain import HandoffStatus, Layer
from layered_memory.memory.record import MemoryRecord
from layered_memory.memory.service import MemoryService
from layered_memory.retrieval.embeddings import Embedder, build_embedder
from layered_memory.retrieval.index import (
    SearchHit,
    SearchIndex,
    build_context_block,
    build_index,
)
from layered_memory.store.db import (
    build_engine,
    create_session_factory,
    init_db,
    session_scope,
)


class LayeredMemory:
    """Punto de entrada principal para consumir layered-memory como libreria.

    Maneja el ciclo de vida de la base de datos, embedder, indexador y
    transacciones de forma transparente.
    """

    def __init__(
        self,
        database_url: str | None = None,
        *,
        backend: Literal["hash", "openai", "hybrid"] | None = None,
        embedder: Embedder | None = None,
        settings: Settings | None = None,
        echo: bool = False,
        embed_artifacts: bool = False,
    ) -> None:
        if settings is not None:
            self.settings = settings
        else:
            overrides: dict[str, Any] = {}
            if database_url is not None:
                overrides["database_url"] = database_url
            if backend is not None:
                overrides["embedding_backend"] = backend
            self.settings = Settings(**overrides)

        self.engine: Engine = build_engine(self.settings.database_url, echo=echo)
        init_db(self.engine)
        self.session_factory: sessionmaker[Session] = create_session_factory(self.engine)

        self.embedder: Embedder = embedder or build_embedder(self.settings)
        self.index: SearchIndex = build_index(self.settings, self.embedder)
        self.service: MemoryService = MemoryService(
            self.embedder, embed_artifacts=embed_artifacts
        )
        self.handoff_queue: HandoffQueue = HandoffQueue()

    @classmethod
    def from_settings(cls, settings: Settings, **kwargs: Any) -> LayeredMemory:
        """Crea una instancia a partir de una configuracion existente."""
        return cls(settings=settings, **kwargs)

    @contextmanager
    def session(self) -> Iterator[Session]:
        """Provee una sesion transaccional explicita para operaciones agrupadas."""
        with session_scope(self.session_factory) as sess:
            yield sess

    # ------------------------------------------------------------- Memorias

    def capture(
        self,
        content: str,
        *,
        title: str | None = None,
        namespace: str = "default",
        source: str | None = None,
        tags: Sequence[str] = (),
        extra: dict[str, Any] | None = None,
        embed: bool = True,
    ) -> MemoryRecord:
        """Registra contenido literal en la capa ``raw``."""
        with session_scope(self.session_factory) as session:
            return self.service.capture(
                session,
                content,
                title=title,
                namespace=namespace,
                source=source,
                tags=tags,
                extra=extra,
                embed=embed,
            )

    def distill(
        self,
        raw_id: str,
        *,
        title: str,
        content: str,
        tags: Sequence[str] = (),
        source: str | None = None,
        extra: dict[str, Any] | None = None,
        embed: bool = True,
    ) -> MemoryRecord:
        """Destila una memoria ``raw`` en un ``insight`` duradero."""
        with session_scope(self.session_factory) as session:
            return self.service.distill(
                session,
                raw_id,
                title=title,
                content=content,
                tags=tags,
                source=source,
                extra=extra,
                embed=embed,
            )

    def produce(
        self,
        insight_id: str,
        *,
        title: str,
        content: str,
        tags: Sequence[str] = (),
        source: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> MemoryRecord:
        """Crea un ``artifact`` sintetizado a partir de un insight."""
        with session_scope(self.session_factory) as session:
            return self.service.produce(
                session,
                insight_id,
                title=title,
                content=content,
                tags=tags,
                source=source,
                extra=extra,
            )

    def get(self, memory_id: str, *, namespace: str = "default") -> MemoryRecord:
        """Obtiene una memoria por su ID."""
        with session_scope(self.session_factory) as session:
            return self.service.get(session, memory_id, namespace=namespace)

    def children(self, memory_id: str, *, namespace: str = "default") -> list[MemoryRecord]:
        """Obtiene las memorias hijas (promociones directas)."""
        with session_scope(self.session_factory) as session:
            return self.service.children(session, memory_id, namespace=namespace)

    def delete(self, memory_id: str, *, namespace: str = "default") -> None:
        """Elimina una memoria desvinculando a sus descendientes."""
        with session_scope(self.session_factory) as session:
            self.service.delete(session, memory_id, namespace=namespace)

    def stats(self, *, namespace: str = "default") -> dict[str, Any]:
        """Metricas de memorias por capa y cobertura de indexacion."""
        with session_scope(self.session_factory) as session:
            return self.service.stats(session, namespace=namespace)

    def pending_raw(
        self, *, namespace: str = "default", limit: int = 20
    ) -> list[MemoryRecord]:
        """Capturas pendientes de destilar en el namespace."""
        with session_scope(self.session_factory) as session:
            return self.service.pending_raw(session, namespace=namespace, limit=limit)

    def reindex(self, *, namespace: str = "default", batch_size: int = 128) -> int:
        """Reindexa todos los vectores del namespace."""
        with session_scope(self.session_factory) as session:
            return self.service.reindex(session, namespace=namespace, batch_size=batch_size)

    # ------------------------------------------------------------ Busqueda

    def search(
        self,
        query: str,
        *,
        namespace: str = "default",
        layers: Sequence[Layer] | None = None,
        tags: Sequence[str] = (),
        k: int = 5,
        min_score: float = 0.0,
    ) -> list[SearchHit]:
        """Busqueda de memorias usando el indice configurado (vectorial o hibrido)."""
        with session_scope(self.session_factory) as session:
            return self.index.search(
                session,
                query,
                namespace=namespace,
                layers=layers,
                tags=tags,
                k=k,
                min_score=min_score,
            )

    def get_context_block(
        self,
        query: str,
        *,
        namespace: str = "default",
        layers: Sequence[Layer] | None = None,
        tags: Sequence[str] = (),
        k: int = 5,
        min_score: float = 0.0,
        max_chars: int = 4000,
        include_ids: bool = True,
    ) -> str:
        """Busca y genera directamente el bloque de texto para el prompt del LLM."""
        hits = self.search(
            query,
            namespace=namespace,
            layers=layers,
            tags=tags,
            k=k,
            min_score=min_score,
        )
        return build_context_block(hits, max_chars=max_chars, include_ids=include_ids)

    # ------------------------------------------------------------- Handoffs

    def enqueue_handoff(
        self,
        reason: str,
        *,
        namespace: str = "default",
        session_id: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> HandoffRecord:
        """Encola una solicitud de escalado."""
        with session_scope(self.session_factory) as session:
            return self.handoff_queue.enqueue(
                session,
                reason,
                namespace=namespace,
                session_id=session_id,
                context=context,
            )

    def claim_handoff(
        self,
        handoff_id: str,
        *,
        claimed_by: str = "worker",
    ) -> HandoffRecord:
        """Reclama atomicamente un handoff encolado."""
        with session_scope(self.session_factory) as session:
            return self.handoff_queue.claim(
                session,
                handoff_id,
                claimed_by=claimed_by,
            )

    def claim_next_handoff(
        self,
        *,
        namespace: str = "default",
        claimed_by: str = "worker",
    ) -> HandoffRecord | None:
        """Reclama la peticion encolada mas antigua."""
        with session_scope(self.session_factory) as session:
            return self.handoff_queue.claim_next(
                session,
                namespace=namespace,
                claimed_by=claimed_by,
            )

    def resolve_handoff(
        self,
        handoff_id: str,
        resolution: str,
        *,
        resolved_by: str = "human",
    ) -> HandoffRecord:
        """Resuelve un handoff previamente reclamado."""
        with session_scope(self.session_factory) as session:
            return self.handoff_queue.resolve(
                session,
                handoff_id,
                resolution,
                resolved_by=resolved_by,
            )

    def cancel_handoff(
        self,
        handoff_id: str,
        *,
        resolved_by: str = "system",
    ) -> HandoffRecord:
        """Cancela un handoff."""
        with session_scope(self.session_factory) as session:
            return self.handoff_queue.cancel(
                session,
                handoff_id,
                resolved_by=resolved_by,
            )

    def list_handoffs(
        self,
        *,
        namespace: str = "default",
        status: HandoffStatus | None = None,
        limit: int = 50,
    ) -> list[HandoffRecord]:
        """Lista handoffs segun estado y namespace."""
        with session_scope(self.session_factory) as session:
            return self.handoff_queue.list(
                session,
                namespace=namespace,
                status=status,
                limit=limit,
            )

    # -------------------------------------------------------- Ciclo de vida

    def close(self) -> None:
        """Cierra el motor de base de datos y libera recursos."""
        if hasattr(self.embedder, "close"):
            with suppress(Exception):
                self.embedder.close()  # type: ignore[union-attr]
        self.engine.dispose()

    def __enter__(self) -> LayeredMemory:
        return self

    def __exit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        self.close()


__all__ = ["LayeredMemory"]

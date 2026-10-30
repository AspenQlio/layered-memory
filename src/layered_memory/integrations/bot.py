"""Adaptador de memoria para bots conversacionales y agentes reactivos.

Permite registrar turnos de dialogo en la capa ``raw``, recuperar contexto
relevante mediante busqueda vectorial o hibrida antes de responder, e inyectar
bloques de contexto directamente en el prompt del sistema del LLM.
"""

from __future__ import annotations

from collections.abc import Sequence
from types import TracebackType
from typing import Any

from sqlalchemy import update

from layered_memory.client import LayeredMemory
from layered_memory.domain import Layer, RawStatus
from layered_memory.memory.record import MemoryRecord
from layered_memory.retrieval.index import SearchHit
from layered_memory.store.models import Memory


class BotMemoryAdapter:
    """Adaptador de memoria externa optimizado para ciclos conversacionales.

    Puede envolver una instancia existente de :class:`LayeredMemory` o
    inicializar una propia a partir de una URL de base de datos.
    """

    def __init__(
        self,
        memory: LayeredMemory | None = None,
        *,
        database_url: str | None = None,
        default_namespace: str = "bot",
        **memory_kwargs: Any,
    ) -> None:
        if memory is not None:
            self.memory = memory
        else:
            self.memory = LayeredMemory(database_url=database_url, **memory_kwargs)
        self.default_namespace = default_namespace

    # --------------------------------------------------- Dialogo y Captura

    def record_turn(
        self,
        user_message: str,
        bot_response: str,
        *,
        user_id: str = "user",
        namespace: str | None = None,
        tags: Sequence[str] = (),
        metadata: dict[str, Any] | None = None,
    ) -> MemoryRecord:
        """Registra un turno conversacional completo en la capa ``raw``."""
        ns = namespace or self.default_namespace
        clean_user = user_message.strip()
        clean_bot = bot_response.strip()

        content = f"[User: {user_id}]\n{clean_user}\n\n[Bot]\n{clean_bot}"
        derived_title = f"Turno: {clean_user[:60]}"
        if len(clean_user) > 60:
            derived_title += "..."

        all_tags = ["dialog", "turn", *tags]
        extra_info: dict[str, Any] = {
            "user_id": user_id,
            "user_message": clean_user,
            "bot_response": clean_bot,
            **(metadata or {}),
        }

        return self.memory.capture(
            content,
            title=derived_title,
            namespace=ns,
            tags=all_tags,
            extra=extra_info,
            source=f"bot:{user_id}",
        )

    # ---------------------------------------------------- Recuperacion RAG

    def recall(
        self,
        query: str,
        *,
        namespace: str | None = None,
        k: int = 5,
        min_score: float = 0.0,
        max_chars: int = 2000,
        layers: Sequence[Layer] | None = None,
        tags: Sequence[str] = (),
    ) -> str:
        """Recupera memorias relevantes y genera un bloque de texto listo para inyectar."""
        ns = namespace or self.default_namespace
        return self.memory.get_context_block(
            query,
            namespace=ns,
            layers=layers,
            tags=tags,
            k=k,
            min_score=min_score,
            max_chars=max_chars,
        )

    def search(
        self,
        query: str,
        *,
        namespace: str | None = None,
        k: int = 5,
        min_score: float = 0.0,
        layers: Sequence[Layer] | None = None,
        tags: Sequence[str] = (),
    ) -> list[SearchHit]:
        """Busca y devuelve los resultados estructurados."""
        ns = namespace or self.default_namespace
        return self.memory.search(
            query,
            namespace=ns,
            layers=layers,
            tags=tags,
            k=k,
            min_score=min_score,
        )

    def augment_prompt(
        self,
        base_system_prompt: str,
        query: str,
        *,
        namespace: str | None = None,
        max_chars: int = 2000,
        k: int = 5,
        min_score: float = 0.0,
        header: str = "--- MEMORIA HISTÓRICA RELEVANTE ---",
    ) -> str:
        """Aumenta el prompt del sistema con contexto recordado si existen coincidencias."""
        context = self.recall(
            query,
            namespace=namespace,
            max_chars=max_chars,
            k=k,
            min_score=min_score,
        )
        if not context.strip():
            return base_system_prompt

        return f"{base_system_prompt.rstrip()}\n\n{header}\n{context}\n"

    # --------------------------------------------------------- Destilacion

    def pending_turns(
        self, *, namespace: str | None = None, limit: int = 20
    ) -> list[MemoryRecord]:
        """Obtiene turnos crudos pendientes de ser destilados en conocimiento."""
        ns = namespace or self.default_namespace
        return self.memory.pending_raw(namespace=ns, limit=limit)

    def distill_turns(
        self,
        turn_ids: Sequence[str],
        *,
        title: str,
        insight: str,
        namespace: str | None = None,
        tags: Sequence[str] = (),
        extra: dict[str, Any] | None = None,
    ) -> MemoryRecord:
        """Sintetiza multiples turnos de dialogo en una memoria de tipo insight."""
        if not turn_ids:
            raise ValueError("debe proporcionar al menos un turn_id para destilar")

        ns = namespace or self.default_namespace
        primary_id = turn_ids[0]
        other_ids = turn_ids[1:]

        insight_record = self.memory.distill(
            primary_id,
            title=title,
            content=insight,
            tags=["distilled", *tags],
            extra={"distilled_turn_ids": list(turn_ids), **(extra or {})},
        )

        # Si habia mas turnos agrupados, marcarlos tambien como destilados
        if other_ids:
            with self.memory.session() as session:
                session.execute(
                    update(Memory)
                    .where(Memory.id.in_(other_ids), Memory.namespace == ns)
                    .values(status=RawStatus.DISTILLED.value)
                )

        return insight_record

    # -------------------------------------------------------- Ciclo de vida

    def close(self) -> None:
        """Libera recursos."""
        self.memory.close()

    def __enter__(self) -> BotMemoryAdapter:
        return self

    def __exit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        self.close()


__all__ = ["BotMemoryAdapter"]

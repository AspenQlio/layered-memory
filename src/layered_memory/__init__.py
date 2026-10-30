"""layered-memory: memoria por capas para agentes de IA.

El flujo es siempre el mismo: algo llega crudo (``raw``), se destila en
conocimiento revisable (``insight``) y se convierte en producto
(``artifact``). Cada promocion conserva el rastro de su origen.
"""

from __future__ import annotations

from layered_memory.agents.errors import (
    EmptyHandoffFieldError,
    HandoffConflictError,
    HandoffNotFoundError,
)
from layered_memory.agents.handoff import HandoffQueue
from layered_memory.agents.record import HandoffRecord
from layered_memory.client import LayeredMemory
from layered_memory.config import Settings
from layered_memory.domain import HandoffStatus, Layer, RawStatus
from layered_memory.integrations.bot import BotMemoryAdapter
from layered_memory.memory.errors import EmptyMemoryContentError, MemoryNotFoundError
from layered_memory.memory.record import MemoryRecord
from layered_memory.memory.service import MemoryService
from layered_memory.retrieval.embeddings import (
    Embedder,
    HashingEmbedder,
    OpenAICompatEmbedder,
    build_embedder,
)
from layered_memory.retrieval.hybrid import HybridIndex
from layered_memory.retrieval.index import (
    SearchHit,
    SearchIndex,
    VectorIndex,
    build_context_block,
    build_index,
)

__version__ = "0.2.0"

__all__ = [
    "BotMemoryAdapter",
    "Embedder",
    "EmptyHandoffFieldError",
    "EmptyMemoryContentError",
    "HandoffConflictError",
    "HandoffNotFoundError",
    "HandoffQueue",
    "HandoffRecord",
    "HandoffStatus",
    "HashingEmbedder",
    "HybridIndex",
    "Layer",
    "LayeredMemory",
    "MemoryNotFoundError",
    "MemoryRecord",
    "MemoryService",
    "OpenAICompatEmbedder",
    "RawStatus",
    "SearchHit",
    "SearchIndex",
    "Settings",
    "VectorIndex",
    "__version__",
    "build_context_block",
    "build_embedder",
    "build_index",
]

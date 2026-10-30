"""Pruebas del cliente de alto nivel LayeredMemory."""

from __future__ import annotations

import pytest

from layered_memory import (
    HandoffStatus,
    Layer,
    LayeredMemory,
    MemoryNotFoundError,
    RawStatus,
    Settings,
)


@pytest.fixture
def client() -> LayeredMemory:
    mem = LayeredMemory("sqlite:///:memory:", backend="hash")
    yield mem
    mem.close()


def test_client_capture_and_get(client: LayeredMemory) -> None:
    rec = client.capture(
        "El servidor de base de datos se reinicia a las 03:00 UTC.",
        title="Ventana de mantencion",
        namespace="ops",
        tags=["postgres", "mantenimiento"],
        extra={"env": "prod"},
    )

    assert len(rec.id) == 32
    assert rec.layer is Layer.RAW
    assert rec.status is RawStatus.PENDING
    assert rec.title == "Ventana de mantencion"
    assert rec.tags == ["postgres", "mantenimiento"]

    fetched = client.get(rec.id, namespace="ops")
    assert fetched.id == rec.id
    assert fetched.content == rec.content
    assert fetched.extra == {"env": "prod"}


def test_client_distill_and_produce(client: LayeredMemory) -> None:
    raw = client.capture(
        "Reporte de incidencia: corte de red en el datacenter secundario.",
        title="Incidencia Red",
    )
    assert raw.status is RawStatus.PENDING

    insight = client.distill(
        raw.id,
        title="Falta redundancia de enlaces",
        content="El datacenter secundario requiere un segundo carrier.",
        tags=["redes", "alta-disponibilidad"],
    )
    assert insight.layer is Layer.INSIGHT
    assert insight.parent_id == raw.id

    # El raw original debio quedar marcado como distilled
    raw_updated = client.get(raw.id)
    assert raw_updated.status is RawStatus.DISTILLED

    artifact = client.produce(
        insight.id,
        title="SLA y Arquitectura de Enlaces",
        content="Documento final de contratacion de carrier.",
    )
    assert artifact.layer is Layer.ARTIFACT
    assert artifact.parent_id == insight.id

    children = client.children(raw.id)
    assert len(children) == 1
    assert children[0].id == insight.id


def test_client_search_and_context_block(client: LayeredMemory) -> None:
    client.capture(
        "Python 3.12 introduce mejoras de rendimiento en el interprete.",
        title="Novedades Python",
        tags=["python", "rendimiento"],
    )
    client.capture(
        "PostgreSQL 17 mejora el rendimiento de vacuum y consultas jsonb.",
        title="Novedades Postgres",
        tags=["postgres", "bd"],
    )

    hits = client.search("python rendimiento", k=5)
    assert len(hits) >= 1
    assert hits[0].record.title == "Novedades Python"

    context_block = client.client_block = client.get_context_block(
        "python rendimiento", k=1, max_chars=500
    )
    assert "Novedades Python" in context_block
    assert "Python 3.12" in context_block


def test_client_stats_and_pending_raw(client: LayeredMemory) -> None:
    stats_empty = client.stats()
    assert stats_empty["total"] == 0

    raw1 = client.capture("Nota 1")
    raw2 = client.capture("Nota 2")

    stats = client.stats()
    assert stats["total"] == 2
    assert stats["pending_distillation"] == 2

    pending = client.pending_raw(limit=10)
    assert len(pending) == 2
    assert {p.id for p in pending} == {raw1.id, raw2.id}

    client.distill(raw1.id, title="Destilado 1", content="Insight 1")

    stats_after = client.stats()
    assert stats_after["pending_distillation"] == 1
    pending_after = client.pending_raw()
    assert len(pending_after) == 1
    assert pending_after[0].id == raw2.id


def test_client_delete(client: LayeredMemory) -> None:
    raw = client.capture("Dato temporal")
    client.delete(raw.id)

    with pytest.raises(MemoryNotFoundError):
        client.get(raw.id)


def test_client_handoff_lifecycle(client: LayeredMemory) -> None:
    # Encolar
    h = client.enqueue_handoff(
        "Consulta legal ambigua",
        session_id="session_123",
        namespace="support",
        context={"user": "aspen"},
    )
    assert h.status is HandoffStatus.QUEUED
    assert h.session_id == "session_123"

    # Listar
    queued = client.list_handoffs(namespace="support", status=HandoffStatus.QUEUED)
    assert len(queued) == 1
    assert queued[0].id == h.id

    # Reclamar
    claimed = client.claim_handoff(h.id, claimed_by="humano_santi")
    assert claimed.status is HandoffStatus.CLAIMED
    assert claimed.claimed_by == "humano_santi"

    # Resolver
    resolved = client.resolve_handoff(
        h.id,
        "Aclarado y contestado al usuario.",
        resolved_by="humano_santi",
    )
    assert resolved.status is HandoffStatus.RESOLVED
    assert resolved.resolution == "Aclarado y contestado al usuario."


def test_client_handoff_cancel(client: LayeredMemory) -> None:
    h = client.enqueue_handoff(
        "Peticion redundante", namespace="test"
    )
    cancelled = client.cancel_handoff(
        h.id, resolved_by="admin"
    )
    assert cancelled.status is HandoffStatus.CANCELLED


def test_client_from_settings() -> None:
    settings = Settings(database_url="sqlite:///:memory:", embedding_dim=128)
    with LayeredMemory.from_settings(settings) as mem:
        rec = mem.capture("Test con settings")
        assert rec.content == "Test con settings"


def test_client_session_context_manager(client: LayeredMemory) -> None:
    with client.session() as session:
        # Se puede acceder directamente a la sesion transaccional
        rec = client.service.capture(session, "Acceso directo a sesion")
        assert len(rec.id) == 32

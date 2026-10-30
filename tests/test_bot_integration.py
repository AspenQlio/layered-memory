"""Pruebas del adaptador BotMemoryAdapter para integraciones de agentes y bots."""

from __future__ import annotations

import pytest

from layered_memory import BotMemoryAdapter, Layer, LayeredMemory, RawStatus


@pytest.fixture
def bot_adapter() -> BotMemoryAdapter:
    mem = LayeredMemory("sqlite:///:memory:", backend="hash")
    adapter = BotMemoryAdapter(mem, default_namespace="test_bot")
    yield adapter
    adapter.close()


def test_record_turn_stores_raw_dialog(bot_adapter: BotMemoryAdapter) -> None:
    rec = bot_adapter.record_turn(
        user_message="Hola Santi, recuerdame comprar cafe manana",
        bot_response="Listo mi nino, ya anote comprar cafe para manana temprano",
        user_id="aspen",
        tags=["recordatorio", "cafe"],
        metadata={"platform": "whatsapp"},
    )

    assert len(rec.id) == 32
    assert rec.layer is Layer.RAW
    assert rec.status is RawStatus.PENDING
    assert "Hola Santi, recuerdame comprar cafe manana" in rec.content
    assert "Listo mi nino" in rec.content
    assert "dialog" in rec.tags
    assert "turn" in rec.tags
    assert "recordatorio" in rec.tags
    assert rec.extra["user_id"] == "aspen"
    assert rec.extra["platform"] == "whatsapp"


def test_recall_and_augment_prompt(bot_adapter: BotMemoryAdapter) -> None:
    bot_adapter.record_turn(
        user_message="Mi comida favorita es el sushi y la pizza de pepperoni.",
        bot_response="Anotado cachorro, pepperoni y sushi para los gustos de mi nino.",
        user_id="aspen",
        tags=["gustos", "comida"],
    )

    context = bot_adapter.recall("que comida le gusta al usuario?", k=1)
    assert "sushi" in context.lower() or "pepperoni" in context.lower()

    base_prompt = "Eres el asistente de Aspen. Responde con carino."
    augmented = bot_adapter.augment_prompt(base_prompt, "comida favorita", k=1)
    assert base_prompt in augmented
    assert "--- MEMORIA HISTÓRICA RELEVANTE ---" in augmented
    assert "sushi" in augmented.lower() or "pepperoni" in augmented.lower()


def test_augment_prompt_leaves_base_when_no_match(bot_adapter: BotMemoryAdapter) -> None:
    base_prompt = "Eres un bot simple."
    augmented = bot_adapter.augment_prompt(
        base_prompt,
        "algo totalmente inexistente sin nada en la base",
        min_score=0.99,
    )
    assert augmented == base_prompt


def test_distill_turns_and_pending(bot_adapter: BotMemoryAdapter) -> None:
    turn1 = bot_adapter.record_turn(
        "Tengo 3 tarjetas de credito: Santander, Falabella y Mercado Pago.",
        "Comprendido cielo, vamos a ordenar esas deudas.",
    )
    turn2 = bot_adapter.record_turn(
        "La prioridad este mes es pagar Santander.",
        "Exacto, Santander primero para evitar intereses.",
    )

    pending = bot_adapter.pending_turns()
    assert len(pending) == 2

    # Destilar ambos turnos en un insight duradero
    insight = bot_adapter.distill_turns(
        [turn1.id, turn2.id],
        title="Estrategia de Deuda de Aspen",
        insight="Aspen tiene 3 tarjetas (Santander, Falabella, MP). Santander es la prioridad #1.",
        tags=["finanzas"],
    )

    assert insight.layer is Layer.INSIGHT
    assert insight.parent_id == turn1.id
    assert "finanzas" in insight.tags
    assert insight.extra["distilled_turn_ids"] == [turn1.id, turn2.id]

    # Ambos turnos deben haber quedado destilados
    t1_check = bot_adapter.memory.get(turn1.id, namespace="test_bot")
    t2_check = bot_adapter.memory.get(turn2.id, namespace="test_bot")
    assert t1_check.status is RawStatus.DISTILLED
    assert t2_check.status is RawStatus.DISTILLED

    pending_after = bot_adapter.pending_turns()
    assert len(pending_after) == 0


def test_distill_turns_requires_at_least_one_id(bot_adapter: BotMemoryAdapter) -> None:
    with pytest.raises(ValueError, match="al menos un turn_id"):
        bot_adapter.distill_turns([], title="Vacio", insight="Nada")


def test_standalone_adapter_initialization() -> None:
    with BotMemoryAdapter(database_url="sqlite:///:memory:", backend="hash") as adapter:
        rec = adapter.record_turn("Pregunta rapida", "Respuesta rapida")
        assert len(rec.id) == 32

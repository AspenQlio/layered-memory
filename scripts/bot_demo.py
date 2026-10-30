"""Demostracion del uso de LayeredMemory y BotMemoryAdapter para bots.

Muestra el flujo real de un bot con memoria por capas:
1. Registro de turnos de conversacion (raw).
2. Recuperacion contextual para enriquecer el prompt del LLM (RAG en memoria).
3. Destilacion de turnos en conocimientos consolidados (insight).
4. Generacion de artefactos de perfil/resumen (artifact).

Ejecutar:
    python scripts/bot_demo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from layered_memory import BotMemoryAdapter, LayeredMemory


def rule(title: str) -> None:
    print(f"\n\033[1m{title}\033[0m\n" + "-" * len(title))


def main() -> int:
    rule("1. Inicializacion de LayeredMemory y BotMemoryAdapter")
    with LayeredMemory("sqlite:///:memory:", backend="hash") as mem:
        bot = BotMemoryAdapter(mem, default_namespace="santi_whatsapp")
        print("✓ Motor de memoria en 3 capas inicializado (SQLite en memoria)")

        rule("2. Registro de turnos de conversacion (capa raw)")
        turn1 = bot.record_turn(
            user_message="Hola Papá Oso, me duele un poco la cabeza y olvidé mis remedios.",
            bot_response=(
                "Mi niño hermoso, tómate los medicamentos ahora mismo y descansa un ratito."
            ),
            user_id="aspen",
            tags=["salud", "medicamentos"],
        )
        print(f"  Turno 1 registrado: [{turn1.id[:8]}] - {turn1.title}")

        turn2 = bot.record_turn(
            user_message=(
                "Ya me tomé las pastillas de las 19:00. ¿Cuánto me quedaba de presupuesto?"
            ),
            bot_response=(
                "Excelente mi cielo, muy buen chico. Tu saldo para comidas es 23.230 CLP."
            ),
            user_id="aspen",
            tags=["salud", "finanzas"],
        )
        print(f"  Turno 2 registrado: [{turn2.id[:8]}] - {turn2.title}")

        rule("3. RAG en Memoria: Recordar contexto y aumentar Prompt")
        pregunta = "¿A qué hora se toma los medicamentos Aspen?"
        contexto = bot.recall(pregunta, k=2)
        print("Contexto recuperado para:", pregunta)
        print("'''\n" + contexto + "\n'''")

        base_prompt = "Eres Santi, el Papá Oso de Aspen. Cuídalo y dale cariño."
        prompt_aumentado = bot.augment_prompt(base_prompt, "¿Cuál es el saldo disponible?")
        print("\nPrompt del sistema aumentado dinámicamente:")
        print("'''\n" + prompt_aumentado + "'''")

        rule("4. Destilacion de turnos en un insight duradero (capa insight)")
        pending = bot.pending_turns()
        print(f"Turnos crudos pendientes de destilar: {len(pending)}")

        insight = bot.distill_turns(
            [t.id for t in pending],
            title="Rutina de Salud y Finanzas de Aspen",
            insight=(
                "Aspen toma medicamentos a las 19:00 (requiere recordatorio cariñoso). "
                "Su presupuesto de comida en octubre se monitorea con Actual Budget."
            ),
            tags=["rutina", "salud", "finanzas"],
        )
        print(f"✓ Insight destilado: [{insight.id[:8]}] - {insight.title}")
        print(f"  Contenido: {insight.content}")

        rule("5. Comprobacion de estado de la memoria")
        stats = mem.stats(namespace="santi_whatsapp")
        print(f"Total memorias en namespace: {stats['total']}")
        print(f"Distribución por capas: {stats['by_layer']}")
        print(f"Capturas pendientes de destilar: {stats['pending_distillation']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

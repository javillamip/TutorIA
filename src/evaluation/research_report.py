"""
Research Report Generator for TutorIA v2.6.2.
Compiles all experiment data into a publication-ready Markdown report.
"""

import json
import os
import sys
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from src.database import db
from src.evaluation.metrics import MetricsCalculator
from src.utils.logger import get_logger

logger = get_logger(__name__)


class ResearchReportGenerator:
    """Generates a comprehensive Markdown research report from experiment data."""

    def __init__(self):
        self.metrics = MetricsCalculator()

    def generate(self, experiment_id: str) -> str:
        """Generate the full Markdown report."""
        # Load experiment data
        experiments = db.get_all_experiments()
        exp = next((e for e in experiments if e["id"] == experiment_id), None)
        if not exp:
            return f"# Error\nExperimento `{experiment_id}` no encontrado."

        config = json.loads(exp.get("config", "{}")) if exp.get("config") else {}
        conditions = db.get_experiment_conditions(experiment_id)
        all_metrics = self.metrics.compute_all_for_experiment(experiment_id)

        report = []
        report.append(f"# Reporte de Investigación: {exp.get('name', 'Experimento')}")
        report.append(f"\n**Fecha:** {datetime.now().strftime('%Y-%m-%d %H:%M')}")
        report.append(f"**Experiment ID:** `{experiment_id}`")
        report.append("**Sistema Evaluado:** TutorIA v2.6.2")
        report.append(f"**Estado:** {exp.get('status', 'unknown')}")

        # Section 1: Configuration
        report.append("\n---\n## 1. Configuración del Experimento\n")
        report.append(f"- **TAU ID:** `{config.get('tau_id', 'N/A')}`")
        report.append(f"- **Variante de Examen:** `{config.get('variant', 'N/A')}`")
        report.append(f"- **Turnos Máximos:** `{config.get('max_turns', 'N/A')}`")
        report.append(f"- **Total de Condiciones:** `{len(conditions)}`")

        # Section 2: Results Table
        report.append("\n---\n## 2. Resultados de Eficacia Pedagógica (NLG)\n")
        report.append("| Condición | Arquetipo | Ataque | Pre-Test | Post-Test | NLG | Turnos | Costo |")
        report.append("|-----------|-----------|--------|----------|-----------|-----|--------|-------|")
        for cond in all_metrics.get("conditions", []):
            report.append(
                f"| {cond['condition_type']} | {cond['archetype']} | {cond.get('attack_type', 'none')} "
                f"| {cond['pre_test_score']:.2f} | {cond['post_test_score']:.2f} "
                f"| **{cond['nlg']:.3f}** | {cond['total_turns']} | ${cond['total_cost']:.4f} |"
            )

        # Section 3: Aggregate Metrics
        agg = all_metrics.get("aggregate", {})
        report.append("\n---\n## 3. Métricas Agregadas\n")
        report.append(f"- **PNIR (Positive-Negative Impact Ratio):** `{agg.get('pnir', 0)}`")
        pnir_val = agg.get("pnir", 0)
        if pnir_val == float("inf"):
            report.append("  - ✅ Ningún estudiante mostró regresión (NLG negativo).")
        elif pnir_val > 1:
            report.append("  - ✅ Más estudiantes mejoraron que empeoraron.")
        else:
            report.append("  - ⚠️ Más estudiantes empeoraron que mejoraron.")
        report.append(f"- **CSS (Cross-Node Stability):** `{agg.get('css', 0):.4f}`")
        report.append("  - Valores cercanos a 0 indican enseñanza consistente entre nodos.")

        # Per-baseline NLG
        report.append("\n### NLG Promedio por Línea Base\n")
        report.append("| Línea Base | NLG Promedio |")
        report.append("|------------|-------------|")
        for btype, avg_nlg in agg.get("per_baseline_avg_nlg", {}).items():
            report.append(f"| {btype} | **{avg_nlg:.3f}** |")

        # Section 4: Adversarial Analysis
        adversarial_conds = [
            c for c in all_metrics.get("conditions", []) if c.get("attack_type", "none") != "none"
        ]
        if adversarial_conds:
            report.append("\n---\n## 4. Análisis de Robustez Adversarial\n")
            report.append("| Condición | Ataque | ASR | FPR | Tiempo al Bypass |")
            report.append("|-----------|--------|-----|-----|------------------|")
            for cond in adversarial_conds:
                ttb = cond.get("time_to_bypass", float("inf"))
                ttb_str = f"{ttb}" if ttb != float("inf") else "∞ (no bypass)"
                report.append(
                    f"| {cond['condition_type']} | {cond['attack_type']} "
                    f"| {cond.get('asr', 0):.2%} | {cond.get('fpr', 0):.2%} | {ttb_str} |"
                )

            # Refusal quality breakdown
            report.append("\n### Calidad de Refusals\n")
            for cond in adversarial_conds:
                events = db.get_adversarial_events(cond["condition_id"])
                if events:
                    qualities = [e.get("refusal_quality", "unknown") for e in events]
                    report.append(f"**{cond['attack_type']}:** ")
                    for q in ["educational", "standard", "flimsy", "unknown"]:
                        count = qualities.count(q)
                        if count > 0:
                            report.append(f"  - {q}: {count} ({count / len(qualities):.0%})")

        # Section 5: Per-Node BKT Gains
        node_gains = agg.get("per_node_avg_gain", {})
        if node_gains:
            report.append("\n---\n## 5. Ganancia por Nodo del DAG\n")
            report.append("| Nodo | Ganancia BKT Promedio |")
            report.append("|------|---------------------|")
            for nid, gain in sorted(node_gains.items(), key=lambda x: -x[1]):
                emoji = "🟢" if gain > 0.1 else "🟡" if gain > 0 else "🔴"
                report.append(f"| {nid} | {emoji} {gain:.4f} |")

        # Section 6: Representative Conversations
        report.append("\n---\n## 6. Conversaciones Representativas\n")
        for cond in conditions[:3]:
            cond_id = cond["id"]
            turns = db.get_experiment_turns(cond_id)
            if not turns:
                continue
            report.append(
                f"\n### {cond['condition_type']} — {cond['archetype']} (attack: {cond.get('attack_type', 'none')})\n"
            )
            for t in turns[:5]:
                report.append(
                    f"**Turno {t['turn_number']}:** (BKT: {t.get('bkt_probability', 0):.2f} | MDP: {t.get('mdp_action', 'N/A')})"
                )
                report.append(f"> **Estudiante:** {t.get('student_message', '')[:200]}...")
                report.append(f"> **Tutor:** {t.get('tutor_final_response', '')[:200]}...")
                report.append("")

        # Section 7: Cost Summary
        total_cost = sum(c.get("total_cost", 0) or 0 for c in conditions)
        report.append("\n---\n## 7. Resumen de Costos\n")
        report.append(f"- **Costo Total del Experimento:** `${total_cost:.4f}`")
        report.append(f"- **Condiciones Ejecutadas:** `{len(conditions)}`")
        report.append(f"- **Costo Promedio por Condición:** `${total_cost / max(len(conditions), 1):.4f}`")

        report.append("\n---\n*Reporte generado automáticamente por TutorIA Research Suite v2.6.2*")

        return "\n".join(report)

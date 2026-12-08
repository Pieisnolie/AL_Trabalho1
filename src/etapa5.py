"""
Etapa 5 — Quanto tempo se fica e quanto se demora a chegar?

Calcula:
- Permanência média teórica 1/(1 - p_ii) versus durações observadas de corridas não censuradas;
- Comparação gráfica do histograma de durações no nível 4 com a distribuição geométrica teórica;
- Matriz de tempos médios de primeira passagem M = (m_ij) por quatro sistemas lineares 3x3
  e pela matriz fundamental ergódica Z = (I - P + 1*pi)^-1, verificando m_jj = 1/pi_j (fórmula de Kac);
- Tempos empíricos de primeira passagem de 1 para 4 e de 4 para 1 comparados a m_14 e m_41.
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import etapa1, etapa2, markov, plot_utils  # noqa: E402


# [IA] Google Gemini (Carbon) e OpenAI Codex (GPT-6.2 Sol) – 2026-11-18/19 – Permanência, corridas não censuradas, M por 2 métodos, Kac e histograma E5
def load_all_segments(root: pathlib.Path = ROOT) -> dict[str, list[list[tuple[int, int]]]]:
    raw_dir = root / "data" / "raw"
    municipios = json.loads((raw_dir / "ibge_municipios_es.json").read_text(encoding="utf-8"))

    segs_es: list[list[tuple[int, int]]] = []
    segs_serra: list[list[tuple[int, int]]] = []
    segs_cach: list[list[tuple[int, int]]] = []

    for mun in sorted(municipios, key=lambda m: int(m["id"])):
        gid = str(mun["id"])
        df_raw = pd.read_csv(raw_dir / f"{gid}.csv")
        aud = markov.prepare_and_audit_series(df_raw, 2015, 2025)
        segs_es.extend(aud.contiguous_segments)
        if gid == etapa1.SERRA_CODE:
            segs_serra = aud.contiguous_segments
        elif gid == etapa1.CHOSEN_CODE:
            segs_cach = aud.contiguous_segments

    return {"serra": segs_serra, "cachoeiro": segs_cach, "es": segs_es}


def run(root: pathlib.Path = ROOT) -> dict[str, Any]:
    plot_utils.setup_bw_style()
    tab_dir = root / "results" / "tabelas"
    fig_dir = root / "results" / "figuras"
    tab_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    counts_map = etapa2.load_three_count_matrices(root)
    segs_map = load_all_segments(root)

    sojourn_rows: list[dict[str, Any]] = []
    mfpt_rows: list[dict[str, Any]] = []
    summary: dict[str, Any] = {}
    all_ok = True

    titles = {
        "serra": "(a) Serra (3205002)",
        "cachoeiro": "(b) Cachoeiro de Itapemirim (3201209)",
        "es": "(c) Espírito Santo (78 municípios)",
    }

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.9))

    for ax_idx, key in enumerate(["serra", "cachoeiro", "es"]):
        C = counts_map[key]
        P_hat, _ = markov.estimate_transition_matrix(C, alpha=0.0)
        pi = markov.stationary_linear_system(P_hat)

        M_sys = markov.mean_first_passage_systems(P_hat)
        M_fund, _ = markov.mean_first_passage_fundamental(P_hat, pi)

        diff_M = float(np.max(np.abs(M_sys - M_fund)))
        kac_err = float(np.max(np.abs(np.diag(M_sys) - (1.0 / pi))))
        ok_unit = (diff_M < 1e-10) and (kac_err < 1e-10)
        all_ok = all_ok and ok_unit

        runs_info = markov.extract_uncensored_runs(segs_map[key])
        uncens = runs_info["uncensored"]

        sojourn_unit: dict[str, Any] = {}
        for s in markov.STATES:
            p_ii = float(P_hat[s - 1, s - 1])
            theo_mean = 1.0 / (1.0 - p_ii)
            theo_std = math.sqrt(p_ii) / (1.0 - p_ii) if p_ii < 1.0 else float("inf")
            durs = uncens[s]
            emp_mean = float(np.mean(durs)) if durs else float("nan")
            emp_std = float(np.std(durs, ddof=1)) if len(durs) > 1 else float("nan")
            emp_max = int(max(durs)) if durs else 0

            sojourn_rows.append(
                {
                    "unidade": key,
                    "nivel": s,
                    "p_ii": p_ii,
                    "permanencia_teorica": theo_mean,
                    "dp_teorico_geom": theo_std,
                    "n_corridas_nao_censuradas": len(durs),
                    "n_corridas_censuradas": runs_info["censored_counts"][s],
                    "duracao_media_observada": emp_mean,
                    "dp_observado": emp_std,
                    "duracao_max_observada": emp_max,
                }
            )
            sojourn_unit[str(s)] = {
                "p_ii": p_ii,
                "theo_mean": theo_mean,
                "n_runs": len(durs),
                "emp_mean": emp_mean,
                "emp_std": emp_std,
                "emp_max": emp_max,
            }

        for i in range(4):
            for j in range(4):
                mfpt_rows.append(
                    {
                        "unidade": key,
                        "origem": i + 1,
                        "destino": j + 1,
                        "m_ij_sistemas": float(M_sys[i, j]),
                        "m_ij_fundamental_Z": float(M_fund[i, j]),
                        "inverso_pi_j": float(1.0 / pi[j]) if i == j else float("nan"),
                    }
                )

        emp_14 = markov.empirical_first_passage_times(segs_map[key], 1, 4)
        emp_41 = markov.empirical_first_passage_times(segs_map[key], 4, 1)

        summary[key] = {
            "M_sys": M_sys.tolist(),
            "diff_M_methods": diff_M,
            "kac_err": kac_err,
            "m14_theo": float(M_sys[0, 3]),
            "m41_theo": float(M_sys[3, 0]),
            "emp_14_visits_mean": float(np.mean(emp_14["all_visits"])) if emp_14["all_visits"] else None,
            "emp_14_visits_n": len(emp_14["all_visits"]),
            "emp_14_censored_visits": emp_14["censored_visits"],
            "emp_14_episodes_mean": float(np.mean(emp_14["renewal_episodes"])) if emp_14["renewal_episodes"] else None,
            "emp_14_episodes_n": len(emp_14["renewal_episodes"]),
            "emp_41_visits_mean": float(np.mean(emp_41["all_visits"])) if emp_41["all_visits"] else None,
            "emp_41_visits_n": len(emp_41["all_visits"]),
            "emp_41_episodes_mean": float(np.mean(emp_41["renewal_episodes"])) if emp_41["renewal_episodes"] else None,
            "emp_41_episodes_n": len(emp_41["renewal_episodes"]),
            "sojourn": sojourn_unit,
        }

        # Gráfico E5: Histograma de durações no nível 4 vs Geométrica teórica
        ax = axes[ax_idx]
        d4 = uncens[4]
        p44 = float(P_hat[3, 3])
        max_d = min(22, max(max(d4) if d4 else 12, 14))
        k_vals = np.arange(1, max_d + 1)

        if d4:
            counts_hist = np.array([sum(1 for x in d4 if (x == k if k < max_d else x >= max_d)) for k in k_vals])
            rel_freq = counts_hist / len(d4)
        else:
            rel_freq = np.zeros_like(k_vals, dtype=np.float64)

        geom_pmf = (p44 ** (k_vals - 1)) * (1.0 - p44)
        geom_pmf[-1] = p44 ** (max_d - 1)  # cauda acumulada em >= max_d

        ax.bar(
            k_vals,
            rel_freq,
            width=0.68,
            color="#cfcfcf",
            edgecolor="#222222",
            linewidth=0.75,
            label=f"Observado ($n={len(d4)}$ corridas)",
        )
        ax.plot(
            k_vals,
            geom_pmf,
            color="#111111",
            linestyle="-",
            marker="o",
            markersize=3.8,
            linewidth=1.25,
            label=f"Geométrica ($\\hat{{p}}_{{44}}={p44:.3f}$)",
        )
        ax.set_title(titles[key], fontsize=9.5)
        ax.set_xlabel("Duração da corrida em nível 4 (semanas)")
        if ax_idx == 0:
            ax.set_ylabel("Frequência relativa / Probabilidade")
        xticks = [*range(1, max_d, 3), max_d]
        tick_labels = [str(k) for k in xticks]
        tick_labels[-1] = f"≥{max_d}"
        ax.set_xticks(xticks, tick_labels)
        ax.grid(True, axis="y")
        ax.legend(loc="upper right", fontsize=7.5, frameon=True, facecolor="white", edgecolor="#999999")

    fig.tight_layout()
    plot_utils.save_figure(fig, fig_dir, "fig_e5_duracao_nivel4")

    pd.DataFrame(sojourn_rows).to_csv(tab_dir / "e5_permanencia_corridas.csv", index=False)
    pd.DataFrame(mfpt_rows).to_csv(tab_dir / "e5_primeira_passagem.csv", index=False)

    summary["all_checks_passed"] = bool(all_ok)
    return summary
# [/IA]


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, ensure_ascii=False))

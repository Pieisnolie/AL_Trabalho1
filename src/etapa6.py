"""
Etapa 6 — Quando o amarelo acende, o vermelho virá?

Executa:
(a) Nível 4 absorvente: N = (I - Q)^-1, tempo médio t e desvio-padrão até o primeiro vermelho;
(b) Transientes {2, 3} e absorventes {1, 4}: probabilidades de absorção B = N R;
(c) Verificação empírica nos dados: episódios iniciados em 1 -> 2 até primeira visita a 1 ou 4,
    com proporção observada e intervalo de confiança binomial de 95% (Clopper–Pearson e Wilson);
(d) Convergência da soma parcial da série de Neumann sum_{k=0}^K Q^k para (I - Q)^-1.
"""

from __future__ import annotations

import json
import pathlib
import sys
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import etapa2, etapa5, markov, plot_utils  # noqa: E402


# [IA] Google Gemini (Carbon) e OpenAI Codex (GPT-6.2 Sol) – 2026-11-18/19 – Cadeias absorventes, conferências independentes de N/t/B, episódios empíricos IC 95% e série de Neumann E6
def run(root: pathlib.Path = ROOT) -> dict[str, Any]:
    plot_utils.setup_bw_style()
    tab_dir = root / "results" / "tabelas"
    fig_dir = root / "results" / "figuras"
    tab_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    counts_map = etapa2.load_three_count_matrices(root)
    segs_map = etapa5.load_all_segments(root)

    rows_part_a: list[dict[str, Any]] = []
    rows_part_bc: list[dict[str, Any]] = []
    rows_neumann: list[dict[str, Any]] = []
    summary: dict[str, Any] = {}
    all_ok = True

    K_grid = [5, 10, 25, 50, 100, 250, 500, 1000, 1500, 3000]
    neumann_curves: dict[str, list[float]] = {}

    for key in ["serra", "cachoeiro", "es"]:
        C = counts_map[key]
        P_hat, _ = markov.estimate_transition_matrix(C, alpha=0.0)

        # (a) Estado 4 absorvente
        res_a = markov.absorbing_chain_analysis(P_hat, transient_states=[1, 2, 3], absorbing_states=[4])
        # (b) Transientes {2, 3}, absorventes {1, 4}
        res_b = markov.absorbing_chain_analysis(P_hat, transient_states=[2, 3], absorbing_states=[1, 4])
        B = res_b["B"]
        b_row_err = float(np.max(np.abs(B.sum(axis=1) - 1.0)))

        # (c) Episódios empíricos 1 -> 2 -> ... -> {1, 4}
        emp_ep = markov.empirical_yellow_escalation_episodes(segs_map[key])

        # (d) Série parcial de Neumann para Q da parte (a) e da parte (b)
        errs_a: list[float] = []
        errs_b: list[float] = []
        for K_val in K_grid:
            S_a = markov.neumann_partial_sum(res_a["Q"], K_val)
            S_b = markov.neumann_partial_sum(res_b["Q"], K_val)
            err_a = float(np.linalg.norm(res_a["N"] - S_a, ord=1))
            err_b = float(np.linalg.norm(res_b["N"] - S_b, ord=1))
            errs_a.append(err_a)
            errs_b.append(err_b)
            rows_neumann.append(
                {
                    "unidade": key,
                    "K": K_val,
                    "erro_norma1_Q3x3_estado4_abs": err_a,
                    "erro_norma1_Q2x2_estados14_abs": err_b,
                }
            )
        neumann_curves[key] = errs_a

        check_a = markov.absorption_by_iteration(res_a["Q"], res_a["R"], K_grid[-1])
        check_b = markov.absorption_by_iteration(res_b["Q"], res_b["R"], K_grid[-1])
        err_t = float(np.linalg.norm(res_a["t_mean"] - check_a["t_mean"], ord=1))
        err_var = float(np.linalg.norm(res_a["t_var"] - check_a["t_var"], ord=1))
        err_B = float(np.linalg.norm(B - check_b["B"], ord=1))
        ok_unit = (
            b_row_err < 1e-12
            and max(errs_a[-1], errs_b[-1], err_t, err_B) < 1e-10
            and err_var < 1e-8
        )
        all_ok = all_ok and ok_unit

        for idx_s, s_orig in enumerate([1, 2, 3]):
            rows_part_a.append(
                {
                    "unidade": key,
                    "estado_inicial": s_orig,
                    "N_visitas_1": float(res_a["N"][idx_s, 0]),
                    "N_visitas_2": float(res_a["N"][idx_s, 1]),
                    "N_visitas_3": float(res_a["N"][idx_s, 2]),
                    "tempo_medio_ate_4": float(res_a["t_mean"][idx_s]),
                    "variancia_tempo": float(res_a["t_var"][idx_s]),
                    "dp_tempo": float(res_a["t_std"][idx_s]),
                    "erro_absoluto_tempo_medio_iteracao": float(abs(res_a["t_mean"][idx_s] - check_a["t_mean"][idx_s])),
                    "erro_absoluto_variancia_iteracao": float(abs(res_a["t_var"][idx_s] - check_a["t_var"][idx_s])),
                }
            )
        rows_part_a.append(
            {
                "unidade": key,
                "estado_inicial": 4,
                "N_visitas_1": 0.0,
                "N_visitas_2": 0.0,
                "N_visitas_3": 0.0,
                "tempo_medio_ate_4": 0.0,
                "variancia_tempo": 0.0,
                "dp_tempo": 0.0,
                "erro_absoluto_tempo_medio_iteracao": 0.0,
                "erro_absoluto_variancia_iteracao": 0.0,
            }
        )

        rows_part_bc.append(
            {
                "unidade": key,
                "B_2_para_1_teorico": float(B[0, 0]),
                "B_2_para_4_teorico": float(B[0, 1]),
                "B_3_para_1_teorico": float(B[1, 0]),
                "B_3_para_4_teorico": float(B[1, 1]),
                "erro_B_norma1_iteracao": err_B,
                "n_episodios_empiricos_1para2": emp_ep["n_episodes"],
                "n_terminados_em_4": emp_ep["n_ended_4"],
                "n_terminados_em_1": emp_ep["n_ended_1"],
                "n_censurados": emp_ep["censored_episodes"],
                "prop_empirica_4": emp_ep["prop_ended_4"],
                "ic95_exato_inf": emp_ep["ci95_exact"][0],
                "ic95_exato_sup": emp_ep["ci95_exact"][1],
                "ic95_wilson_inf": emp_ep["ci95_wilson"][0],
                "ic95_wilson_sup": emp_ep["ci95_wilson"][1],
            }
        )

        summary[key] = {
            "N_a": res_a["N"].tolist(),
            "t_mean_a": res_a["t_mean"].tolist(),
            "t_var_a": res_a["t_var"].tolist(),
            "t_std_a": res_a["t_std"].tolist(),
            "N_b": res_b["N"].tolist(),
            "B": B.tolist(),
            "B_row_sum_err": b_row_err,
            "empirical_episodes": {
                k: v for k, v in emp_ep.items() if k != "episodes"
            },
            "neumann_err_K3000": errs_a[-1],
            "neumann_err_b_K3000": errs_b[-1],
            "t_mean_iteration_err_l1": err_t,
            "t_var_iteration_err_l1": err_var,
            "B_iteration_err_norm1": err_B,
        }

    # Figura E6: Convergência de Neumann + comparação teórica vs empírica de B_{2,4}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.0))

    styles = {"serra": ("-", "o", "#111111", "Serra"), "cachoeiro": ("--", "s", "#3b3b3b", "Cachoeiro"), "es": ("-.", "^", "#666666", "ES Agregado")}
    for key in ["serra", "cachoeiro", "es"]:
        ls, mk, col, lbl = styles[key]
        ax1.semilogy(
            K_grid,
            np.maximum(neumann_curves[key], 1e-16),
            linestyle=ls,
            marker=mk,
            color=col,
            linewidth=1.25,
            markersize=4.5,
            label=lbl,
        )
    ax1.set_xlabel("Ordem de truncamento $K$ na série $\\sum_{k=0}^K Q^k$")
    ax1.set_ylabel("Erro $\\|(I - Q)^{-1} - S_K\\|_1$ (escala log)")
    ax1.set_title("(a) Convergência da série de Neumann para $N$")
    ax1.grid(True, which="both")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#999999")

    x_pos = np.arange(3)
    width = 0.34
    b24_theo = [summary[k]["B"][0][1] for k in ["serra", "cachoeiro", "es"]]
    b24_emp = [summary[k]["empirical_episodes"]["prop_ended_4"] for k in ["serra", "cachoeiro", "es"]]
    ci_low = [b24_emp[idx] - summary[k]["empirical_episodes"]["ci95_exact"][0] for idx, k in enumerate(["serra", "cachoeiro", "es"])]
    ci_high = [summary[k]["empirical_episodes"]["ci95_exact"][1] - b24_emp[idx] for idx, k in enumerate(["serra", "cachoeiro", "es"])]
    n_eps = [summary[k]["empirical_episodes"]["n_episodes"] for k in ["serra", "cachoeiro", "es"]]

    ax2.bar(x_pos - width / 2, b24_theo, width=width, color="#333333", edgecolor="#111111", label="Modelo Markov ($B_{2,4}$)")
    ax2.bar(
        x_pos + width / 2,
        b24_emp,
        width=width,
        color="#d9d9d9",
        edgecolor="#111111",
        hatch="///",
        yerr=[ci_low, ci_high],
        capsize=4,
        label="Observado (IC 95% exato)",
    )
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f"Serra\n($n={n_eps[0]}$)", f"Cachoeiro\n($n={n_eps[1]}$)", f"ES Agregado\n($n={n_eps[2]}$)"])
    ax2.set_ylim(0.0, 1.05)
    ax2.set_ylabel("Probabilidade de atingir nível 4 antes de 1")
    ax2.set_title("(b) Escalada do amarelo ao vermelho: $B_{2,4}$ vs dados")
    ax2.grid(True, axis="y")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#999999")

    fig.tight_layout()
    plot_utils.save_figure(fig, fig_dir, "fig_e6_neumann_absorcao")

    pd.DataFrame(rows_part_a).to_csv(tab_dir / "e6_tempo_ate_vermelho.csv", index=False)
    pd.DataFrame(rows_part_bc).to_csv(tab_dir / "e6_probabilidade_escalada.csv", index=False)
    pd.DataFrame(rows_neumann).to_csv(tab_dir / "e6_convergencia_neumann.csv", index=False)

    summary["all_checks_passed"] = bool(all_ok)
    return summary
# [/IA]


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, ensure_ascii=False))

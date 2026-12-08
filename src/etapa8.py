"""
Etapa 8 — A dinâmica é a mesma em toda parte e em todo tempo?

Executa:
(a) Sazonalidade no ES agregado: P_A (SE 1–26) e P_B (SE >= 27), teste G^2 de homogeneidade
    por duas implementações independentes com gl = sum(c_i - 1), matriz anual A = P_A^26 P_B^26
    e comparação de sua distribuição estacionária com pi_ES;
(b) Ordem em Serra: cadeia de 2ª ordem em 16 estados (X_{t-1}, X_t), log-verossimilhanças e BIC,
    distribuição estacionária em 16 estados e sua marginal em X_t;
(c) Panorama municipal: para todos os municípios elegíveis do ES, calcula pi_4, |lambda_2| e m_14,
    gera o gráfico de pi_4 contra a população do Censo 2022 (IBGE) destacando Serra e Cachoeiro,
    e exporta a tabela dos 10 maiores pi_4.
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

from src import etapa1, markov, plot_utils  # noqa: E402


# [IA] Google Gemini (Carbon) e OpenAI Codex (GPT-6.2 Sol) – 2026-11-18/19 – Sazonalidade G^2, conferência do produto anual, cadeia de 2ª ordem (16 estados) e panorama municipal E8
def run(root: pathlib.Path = ROOT) -> dict[str, Any]:
    plot_utils.setup_bw_style()
    raw_dir = root / "data" / "raw"
    tab_dir = root / "results" / "tabelas"
    fig_dir = root / "results" / "figuras"
    tab_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    municipios = json.loads((raw_dir / "ibge_municipios_es.json").read_text(encoding="utf-8"))
    municipios_sorted = sorted(municipios, key=lambda m: int(m["id"]))
    pop_map = etapa1.load_censo2022_pop(raw_dir)

    # (a) Contagens sazonais no ES agregado: SE 1–26 vs SE >= 27
    C_A = np.zeros((4, 4), dtype=np.int64)
    C_B = np.zeros((4, 4), dtype=np.int64)
    segs_serra: list[list[tuple[int, int]]] = []
    mun_metrics_rows: list[dict[str, Any]] = []

    for mun in municipios_sorted:
        gid = str(mun["id"])
        nome = mun["nome"]
        df_raw = pd.read_csv(raw_dir / f"{gid}.csv")
        aud = markov.prepare_and_audit_series(df_raw, 2015, 2025)

        if gid == etapa1.SERRA_CODE:
            segs_serra = aud.contiguous_segments

        for seg in aud.contiguous_segments:
            for k in range(len(seg) - 1):
                se_curr, x_curr = seg[k]
                _, x_next = seg[k + 1]
                week_num = se_curr % 100
                if 1 <= week_num <= 26:
                    C_A[x_curr - 1, x_next - 1] += 1
                else:
                    C_B[x_curr - 1, x_next - 1] += 1

        # (c) Municípios elegíveis
        eligible = (aud.valid_transitions >= 400) and all(aud.level_counts[s] >= 5 for s in markov.STATES)
        if eligible:
            C_m = markov.count_transitions_from_segments(aud.contiguous_segments)
            P_m, _ = markov.estimate_transition_matrix(C_m, alpha=0.0)
            pi_m = markov.stationary_linear_system(P_m)
            spec_m = markov.spectral_analysis(P_m)
            M_m = markov.mean_first_passage_systems(P_m)
            mun_metrics_rows.append(
                {
                    "geocode": gid,
                    "municipio": nome,
                    "pop_censo2022": pop_map.get(gid, 0),
                    "transicoes_validas": aud.valid_transitions,
                    "n_nivel_4": aud.level_counts[4],
                    "pi_1": float(pi_m[0]),
                    "pi_2": float(pi_m[1]),
                    "pi_3": float(pi_m[2]),
                    "pi_4": float(pi_m[3]),
                    "mod_lambda_2": spec_m["lambda2_abs"],
                    "meia_vida_semanas": spec_m["half_life"],
                    "m_14": float(M_m[0, 3]),
                    "m_41": float(M_m[3, 0]),
                }
            )

    P_A, SE_A = markov.estimate_transition_matrix(C_A, alpha=0.0)
    P_B, SE_B = markov.estimate_transition_matrix(C_B, alpha=0.0)
    P_ES, _ = markov.estimate_transition_matrix(C_A + C_B, alpha=0.0)
    pi_ES = markov.stationary_linear_system(P_ES)
    pi_A_sem = markov.stationary_linear_system(P_A)
    pi_B_sem = markov.stationary_linear_system(P_B)

    homog_test = markov.likelihood_ratio_homogeneity(C_A, C_B)

    # Matriz anual A = P_A^26 * P_B^26 (início do ano) e B_anual = P_B^26 * P_A^26 (meio do ano)
    PA_26 = markov.matrix_power_squaring(P_A, 26)
    PB_26 = markov.matrix_power_squaring(P_B, 26)
    A_annual = PA_26 @ PB_26
    B_annual = PB_26 @ PA_26
    pi_annual_start = markov.stationary_linear_system(A_annual)
    pi_annual_mid = markov.stationary_linear_system(B_annual)

    annual_sequential = np.eye(4)
    for P_season in (P_A, P_B):
        for _ in range(26):
            annual_sequential = annual_sequential @ P_season
    annual_product_diff = float(np.linalg.norm(A_annual - annual_sequential, ord=1))
    pi_annual_eig = markov.stationary_left_eigenvector(A_annual)
    annual_pi_diff = float(np.linalg.norm(pi_annual_start - pi_annual_eig, ord=1))

    # Trajetória periódica média ao longo das 52 semanas do ciclo estacionário sazonal
    pi_cycle = np.zeros((52, 4), dtype=np.float64)
    curr_dist = pi_annual_start.copy()
    for w in range(26):
        pi_cycle[w] = curr_dist
        curr_dist = curr_dist @ P_A
    for w in range(26, 52):
        pi_cycle[w] = curr_dist
        curr_dist = curr_dist @ P_B
    pi_cycle_avg = pi_cycle.mean(axis=0)

    # Salva matrizes sazonais
    rows_seasonal: list[dict[str, Any]] = []
    for label_s, C_s, P_s, SE_s in [("SE_1_26", C_A, P_A, SE_A), ("SE_27_53", C_B, P_B, SE_B)]:
        for i in range(4):
            for j in range(4):
                rows_seasonal.append(
                    {
                        "semestre": label_s,
                        "origem": i + 1,
                        "destino": j + 1,
                        "n_ij": int(C_s[i, j]),
                        "p_hat": float(P_s[i, j]),
                        "erro_padrao": float(SE_s[i, j]),
                    }
                )
    pd.DataFrame(rows_seasonal).to_csv(tab_dir / "e8_matrizes_sazonais_es.csv", index=False)

    # (b) Cadeia de 2ª ordem em 16 estados para Serra
    order2_serra = markov.second_order_markov_analysis(segs_serra)
    C_serra = markov.count_transitions_from_segments(segs_serra)
    P_serra, _ = markov.estimate_transition_matrix(C_serra, alpha=0.0)
    pi_serra_1st = markov.stationary_linear_system(P_serra)

    # Salva tabela de estacionária 16 estados de Serra
    rows_16: list[dict[str, Any]] = []
    for i in range(4):
        for j in range(4):
            idx16 = 4 * i + j
            rows_16.append(
                {
                    "par_estado": f"({i+1},{j+1})",
                    "x_t_menos_1": i + 1,
                    "x_t": j + 1,
                    "n_observado_par": int(order2_serra["C3"][i, j, :].sum()),
                    "pi_16": float(order2_serra["pi16"][idx16]),
                }
            )
    pd.DataFrame(rows_16).to_csv(tab_dir / "e8_serra_ordem2_16estados.csv", index=False)

    # (c) Tabela completa de municípios elegíveis + Top 10 pi_4
    df_mun = pd.DataFrame(mun_metrics_rows).sort_values("pi_4", ascending=False).reset_index(drop=True)
    df_mun["ranking_pi4"] = np.arange(1, len(df_mun) + 1)
    df_mun.to_csv(tab_dir / "e8_municipios_elegiveis.csv", index=False)
    df_top10 = df_mun.head(10).copy()
    df_top10.to_csv(tab_dir / "e8_top10_pi4.csv", index=False)

    # Figura E8: Gráfico de dispersão de pi_4 contra população Censo 2022 (escala log no eixo x)
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    others_mask = ~df_mun["geocode"].isin([etapa1.SERRA_CODE, etapa1.CHOSEN_CODE])
    sub_others = df_mun[others_mask]
    sub_serra = df_mun[df_mun["geocode"] == etapa1.SERRA_CODE].iloc[0]
    sub_cach = df_mun[df_mun["geocode"] == etapa1.CHOSEN_CODE].iloc[0]

    ax.scatter(
        sub_others["pop_censo2022"],
        sub_others["pi_4"],
        color="#bdbdbd",
        edgecolor="#222222",
        s=46,
        marker="o",
        linewidth=0.85,
        label=f"Demais municípios elegíveis ($n = {len(sub_others)}$)",
        zorder=3,
    )
    ax.scatter(
        [sub_serra["pop_censo2022"]],
        [sub_serra["pi_4"]],
        color="#111111",
        edgecolor="#000000",
        s=95,
        marker="s",
        label=f"Serra (pop. {int(sub_serra['pop_censo2022']):,}; $\\pi_4 = {sub_serra['pi_4']:.3f}$)".replace(",", "."),
        zorder=5,
    )
    ax.scatter(
        [sub_cach["pop_censo2022"]],
        [sub_cach["pi_4"]],
        color="#525252",
        edgecolor="#000000",
        s=105,
        marker="^",
        label=f"Cachoeiro de Itapemirim (pop. {int(sub_cach['pop_censo2022']):,}; $\\pi_4 = {sub_cach['pi_4']:.3f}$)".replace(",", "."),
        zorder=5,
    )

    # Rótulos nos destaques e extremos
    ax.annotate(
        "Serra",
        xy=(sub_serra["pop_censo2022"], sub_serra["pi_4"]),
        xytext=(-38, 12),
        textcoords="offset points",
        fontsize=8.5,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#111111", "lw": 0.8},
    )
    ax.annotate(
        "Cachoeiro de Itapemirim",
        xy=(sub_cach["pop_censo2022"], sub_cach["pi_4"]),
        xytext=(-65, -24),
        textcoords="offset points",
        fontsize=8.5,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#111111", "lw": 0.8},
    )
    # Anota o líder em pi_4
    top1 = df_mun.iloc[0]
    if top1["geocode"] not in (etapa1.SERRA_CODE, etapa1.CHOSEN_CODE):
        ax.annotate(
            f"{top1['municipio']} ($\\pi_4={top1['pi_4']:.3f}$)",
            xy=(top1["pop_censo2022"], top1["pi_4"]),
            xytext=(10, -4),
            textcoords="offset points",
            fontsize=8.0,
        )

    ax.set_xscale("log")
    ax.set_xlabel("População residente no Censo Demográfico 2022 — IBGE (escala logarítmica)")
    ax.set_ylabel("Fração estacionária em nível vermelho ($\\pi_4$)")
    ax.set_title("Relação entre porte populacional e ocupação estacionária do alerta vermelho no ES")
    ax.grid(True, which="both")
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#999999")
    fig.tight_layout()
    plot_utils.save_figure(fig, fig_dir, "fig_e8_pi4_populacao")

    all_ok = bool(
        homog_test["method_diff"] < 1e-10
        and homog_test["df"] == homog_test["df_scipy"]
        and markov.is_stochastic(A_annual, tol=1e-11)
        and order2_serra["structural_ok"]
        and order2_serra["stochastic_ok"]
        and order2_serra["pi16_method_diff"] < 1e-10
        and annual_product_diff < 1e-10
        and annual_pi_diff < 1e-10
        and order2_serra["marginal_consistency_diff"] < 1e-10
    )

    return {
        "all_checks_passed": all_ok,
        "seasonality": {
            "n_trans_A": int(C_A.sum()),
            "n_trans_B": int(C_B.sum()),
            "P_A": P_A.tolist(),
            "P_B": P_B.tolist(),
            "pi_A_sem": pi_A_sem.tolist(),
            "pi_B_sem": pi_B_sem.tolist(),
            "A_annual": A_annual.tolist(),
            "pi_annual_start": pi_annual_start.tolist(),
            "pi_annual_mid": pi_annual_mid.tolist(),
            "pi_cycle_avg": pi_cycle_avg.tolist(),
            "pi_ES_homogeneous": pi_ES.tolist(),
            "homogeneity_test": homog_test,
            "annual_product_diff_norm1": annual_product_diff,
            "annual_pi_method_diff_l1": annual_pi_diff,
        },
        "second_order_serra": {
            k: v
            for k, v in order2_serra.items()
            if k not in ("C3", "P16", "pi16")
        }
        | {
            "P16": order2_serra["P16"].tolist(),
            "pi16_sum": float(np.sum(order2_serra["pi16"])),
            "pi_serra_1st": pi_serra_1st.tolist(),
            "marginal_Xt": order2_serra["marginal_Xt"].tolist(),
            "l1_marginal_vs_pi1": float(np.sum(np.abs(order2_serra["marginal_Xt"] - pi_serra_1st))),
        },
        "municipalities": {
            "n_eligible": len(df_mun),
            "corr_spearman_pop_pi4": float(df_mun["pop_censo2022"].corr(df_mun["pi_4"], method="spearman")),
            "corr_pearson_logpop_pi4": float(np.log10(df_mun["pop_censo2022"]).corr(df_mun["pi_4"])),
            "top10_pi4": df_top10.to_dict(orient="records"),
            "serra_rank": int(sub_serra["ranking_pi4"]),
            "cachoeiro_rank": int(sub_cach["ranking_pi4"]),
        },
    }
# [/IA]


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, ensure_ascii=False))

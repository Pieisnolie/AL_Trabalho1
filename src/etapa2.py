"""
Etapa 2 — Como estimar a matriz e quanto confiar nela?

Estima as matrizes de contagens C = (n_ij), matrizes de transição por máxima verossimilhança P_hat,
erros-padrão assintóticos e matrizes suavizadas de Laplace (alpha = 0,5) para:
- Serra (3205002);
- Cachoeiro de Itapemirim (3201209);
- Espírito Santo agregado (soma das matrizes de contagens dos 78 municípios).
Mede o impacto da suavização na distribuição estacionária via ||pi - pi^(alpha)||_1.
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


# [IA] Google Gemini (Carbon) – 2026-11-18 – Estimação MLE, erros-padrão, suavização de Laplace e mapas de calor E2
def load_three_count_matrices(root: pathlib.Path = ROOT) -> dict[str, np.ndarray]:
    raw_dir = root / "data" / "raw"
    municipios = json.loads((raw_dir / "ibge_municipios_es.json").read_text(encoding="utf-8"))

    C_es = np.zeros((4, 4), dtype=np.int64)
    C_serra = np.zeros((4, 4), dtype=np.int64)
    C_chosen = np.zeros((4, 4), dtype=np.int64)

    for mun in sorted(municipios, key=lambda m: int(m["id"])):
        gid = str(mun["id"])
        df_raw = pd.read_csv(raw_dir / f"{gid}.csv")
        aud = markov.prepare_and_audit_series(df_raw, 2015, 2025)
        C_m = markov.count_transitions_from_segments(aud.contiguous_segments)
        C_es += C_m
        if gid == etapa1.SERRA_CODE:
            C_serra = C_m.copy()
        elif gid == etapa1.CHOSEN_CODE:
            C_chosen = C_m.copy()

    return {
        "serra": C_serra,
        "cachoeiro": C_chosen,
        "es": C_es,
    }


def run(root: pathlib.Path = ROOT) -> dict[str, Any]:
    plot_utils.setup_bw_style()
    tab_dir = root / "results" / "tabelas"
    fig_dir = root / "results" / "figuras"
    tab_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    df_aud = pd.read_csv(root / "results" / "e1_auditoria.csv", dtype={"geocode": str})
    expected_trans = {
        "serra": int(df_aud.loc[df_aud["geocode"] == etapa1.SERRA_CODE, "transicoes_validas"].iloc[0]),
        "cachoeiro": int(df_aud.loc[df_aud["geocode"] == etapa1.CHOSEN_CODE, "transicoes_validas"].iloc[0]),
        "es": int(df_aud["transicoes_validas"].sum()),
    }

    counts_map = load_three_count_matrices(root)
    labels_pretty = {
        "serra": "Serra (3205002)",
        "cachoeiro": "Cachoeiro de Itapemirim (3201209)",
        "es": "Espírito Santo (Agregado — 78 municípios)",
    }

    rows_csv: list[dict[str, Any]] = []
    summary: dict[str, Any] = {}
    all_ok = True

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.1))

    for ax_idx, key in enumerate(["serra", "cachoeiro", "es"]):
        C = counts_map[key]
        P_hat, SE_hat = markov.estimate_transition_matrix(C, alpha=0.0)
        P_lap, SE_lap = markov.estimate_transition_matrix(C, alpha=0.5)

        sum_c = int(C.sum())
        stoch_ok = markov.is_stochastic(P_hat, tol=1e-12) and markov.is_stochastic(P_lap, tol=1e-12)
        count_ok = sum_c == expected_trans[key]
        all_ok = all_ok and stoch_ok and count_ok

        pi_mle = markov.stationary_linear_system(P_hat)
        pi_lap = markov.stationary_linear_system(P_lap)
        l1_laplace_effect = float(np.sum(np.abs(pi_mle - pi_lap)))

        zeros_positions = [(i + 1, j + 1) for i in range(4) for j in range(4) if C[i, j] == 0]

        for i in range(4):
            for j in range(4):
                rows_csv.append(
                    {
                        "unidade": key,
                        "estado_origem": i + 1,
                        "estado_destino": j + 1,
                        "n_ij": int(C[i, j]),
                        "n_i": int(C[i, :].sum()),
                        "p_hat_mle": float(P_hat[i, j]),
                        "erro_padrao_mle": float(SE_hat[i, j]),
                        "p_hat_laplace_05": float(P_lap[i, j]),
                        "erro_padrao_laplace": float(SE_lap[i, j]),
                    }
                )

        summary[key] = {
            "total_transitions": sum_c,
            "expected_transitions": expected_trans[key],
            "stochastic_ok": stoch_ok,
            "max_row_sum_err": float(np.max(np.abs(P_hat.sum(axis=1) - 1.0))),
            "C": C.tolist(),
            "P_hat": P_hat.tolist(),
            "SE": SE_hat.tolist(),
            "P_laplace": P_lap.tolist(),
            "pi_mle": pi_mle.tolist(),
            "pi_laplace": pi_lap.tolist(),
            "l1_pi_diff_laplace": l1_laplace_effect,
            "zero_entries": zeros_positions,
        }

        # Mapa de calor em escala de cinza
        ax = axes[ax_idx]
        im = ax.imshow(P_hat, cmap="Greys", vmin=0.0, vmax=1.0)
        ax.set_xticks(range(4))
        ax.set_yticks(range(4))
        ax.set_xticklabels(["1", "2", "3", "4"])
        ax.set_yticklabels(["1", "2", "3", "4"])
        ax.set_xlabel("Estado seguinte ($X_{t+1}$)")
        if ax_idx == 0:
            ax.set_ylabel("Estado atual ($X_t$)")
        ax.set_title(labels_pretty[key], fontsize=9.5)

        for i in range(4):
            for j in range(4):
                val = P_hat[i, j]
                se = SE_hat[i, j]
                txt_color = "white" if val > 0.52 else "#111111"
                cell_str = f"{val:.3f}\n(±{se:.3f})" if C[i, j] > 0 else f"0,000\n(n=0)"
                ax.text(j, i, cell_str, ha="center", va="center", color=txt_color, fontsize=7.3)

    fig.subplots_adjust(wspace=0.22, right=0.91)
    cbar_ax = fig.add_axes([0.93, 0.16, 0.015, 0.70])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("Probabilidade estimada $\\hat{p}_{ij}$")
    plot_utils.save_figure(fig, fig_dir, "fig_e2_matrizes_calor")

    pd.DataFrame(rows_csv).to_csv(tab_dir / "e2_matrizes_transicao.csv", index=False)

    summary["all_checks_passed"] = bool(all_ok)
    return summary
# [/IA]


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, ensure_ascii=False))

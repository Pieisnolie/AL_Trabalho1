"""
Etapa 4 — Por quanto tempo o presente informa o futuro?

Calcula os autovalores, |lambda_2|, meia-vida n_{1/2} = ln(1/2)/ln|lambda_2|, diagonalização
P = V Lambda V^-1, comparação de P^52 por quadrados sucessivos explícitos versus V Lambda^52 V^-1,
condicionamento kappa_1(V) = ||V||_1 ||V^-1||_1 e gráfico logarítmico da convergência ||e_i P^n - pi||_1
com distinção estrita por tipos de linha e marcadores (impressão P&B).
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

from src import etapa2, markov, plot_utils  # noqa: E402


# [IA] Google Gemini (Carbon) e OpenAI Codex (GPT-6.2 Sol) – 2026-11-18/19 – Análise espectral com conferência pelo polinômio característico, P^52 por 2 métodos e gráfico E4
def run(root: pathlib.Path = ROOT) -> dict[str, Any]:
    plot_utils.setup_bw_style()
    tab_dir = root / "results" / "tabelas"
    fig_dir = root / "results" / "figuras"
    tab_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    counts_map = etapa2.load_three_count_matrices(root)
    titles = {
        "serra": "(a) Serra (3205002)",
        "cachoeiro": "(b) Cachoeiro de Itapemirim (3201209)",
        "es": "(c) Espírito Santo (Agregado)",
    }

    rows_csv: list[dict[str, Any]] = []
    summary: dict[str, Any] = {}
    all_ok = True

    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.1), sharey=True)
    line_styles = ["-", "--", "-.", ":"]
    markers = ["o", "s", "^", "D"]
    gray_shades = ["#111111", "#333333", "#4f4f4f", "#686868"]

    max_n = 55
    n_grid = np.arange(0, max_n + 1)

    for ax_idx, key in enumerate(["serra", "cachoeiro", "es"]):
        C = counts_map[key]
        P_hat, _ = markov.estimate_transition_matrix(C, alpha=0.0)
        pi = markov.stationary_linear_system(P_hat)
        spec = markov.spectral_analysis(P_hat)

        P52_sq = markov.matrix_power_squaring(P_hat, 52)
        P52_diag = markov.matrix_power_diagonalization(P_hat, 52)
        diff_p52_norm1 = float(np.linalg.norm(P52_sq - P52_diag, ord=1))

        ok_unit = max(spec["trace_err"], spec["det_err"], spec["spectrum_method_diff"], diff_p52_norm1) < 1e-10
        all_ok = all_ok and ok_unit

        eigs = spec["eigenvalues"]
        rows_csv.append(
            {
                "unidade": key,
                "lambda_1_real": float(np.real(eigs[0])),
                "lambda_1_imag": float(np.imag(eigs[0])),
                "lambda_2_real": float(np.real(eigs[1])),
                "lambda_2_imag": float(np.imag(eigs[1])),
                "lambda_3_real": float(np.real(eigs[2])),
                "lambda_3_imag": float(np.imag(eigs[2])),
                "lambda_4_real": float(np.real(eigs[3])),
                "lambda_4_imag": float(np.imag(eigs[3])),
                "mod_lambda_2": spec["lambda2_abs"],
                "meia_vida_semanas": spec["half_life"],
                "kappa1_V": spec["kappa1_V"],
                "erro_traco": spec["trace_err"],
                "erro_determinante": spec["det_err"],
                "diff_espectro_max_abs": spec["spectrum_method_diff"],
                "diff_P52_norma1": diff_p52_norm1,
                "possui_complexos": spec["has_complex"],
            }
        )

        summary[key] = {
            "eigenvalues_real": [float(np.real(z)) for z in eigs],
            "eigenvalues_imag": [float(np.imag(z)) for z in eigs],
            "moduli": [float(m) for m in spec["moduli"]],
            "lambda2_abs": spec["lambda2_abs"],
            "half_life": spec["half_life"],
            "kappa1_V": spec["kappa1_V"],
            "trace_err": spec["trace_err"],
            "det_err": spec["det_err"],
            "eigenvalues_characteristic_real": spec["eigenvalues_characteristic"].real.tolist(),
            "eigenvalues_characteristic_imag": spec["eigenvalues_characteristic"].imag.tolist(),
            "spectrum_method_diff": spec["spectrum_method_diff"],
            "diff_P52_norm1": diff_p52_norm1,
            "has_complex": spec["has_complex"],
        }

        # Trajetórias ||e_i P^n - pi||_1 para n = 0..max_n
        curves = np.zeros((4, len(n_grid)), dtype=np.float64)
        P_pow = np.eye(4, dtype=np.float64)
        for step_idx, n_val in enumerate(n_grid):
            if n_val > 0:
                P_pow = P_pow @ P_hat
            for i in range(4):
                curves[i, step_idx] = float(np.sum(np.abs(P_pow[i, :] - pi)))

        ax = axes[ax_idx]
        for i in range(4):
            ax.semilogy(
                n_grid,
                np.maximum(curves[i, :], 1e-16),
                linestyle=line_styles[i],
                color=gray_shades[i],
                linewidth=1.2,
                marker=markers[i],
                markevery=6,
                markersize=4.2,
                label=f"Início $e_{{{i+1}}}$ (nível {i+1})",
            )

        # Reta de referência C * |lambda_2|^n ancorada em n = 5
        lam2 = spec["lambda2_abs"]
        c_ref = float(np.max(curves[:, 5])) / (lam2**5) * 1.35
        ref_line = c_ref * (lam2**n_grid)
        ax.semilogy(
            n_grid,
            np.maximum(ref_line, 1e-16),
            linestyle="-",
            color="#000000",
            linewidth=1.8,
            alpha=0.45,
            label=f"Ref. $C|\\lambda_2|^n$ ($|\\lambda_2|={lam2:.3f}$)",
        )

        ax.set_title(f"{titles[key]}\n$n_{{1/2}} = {spec['half_life']:.2f}$ sem.", fontsize=9.5)
        ax.set_xlabel("Horizonte $n$ (semanas)")
        if ax_idx == 0:
            ax.set_ylabel("Distância $\\|e_i \\hat{P}^n - \\pi\\|_1$ (escala log)")
        ax.set_ylim(2e-4, 3.0)
        ax.grid(True, which="both")
        ax.legend(loc="upper right", fontsize=7.2, frameon=True, facecolor="white", edgecolor="#999999")

    fig.tight_layout()
    plot_utils.save_figure(fig, fig_dir, "fig_e4_convergencia_espectral")

    pd.DataFrame(rows_csv).to_csv(tab_dir / "e4_espectro_convergencia.csv", index=False)
    summary["all_checks_passed"] = bool(all_ok)
    return summary
# [/IA]


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, ensure_ascii=False))

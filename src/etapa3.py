"""
Etapa 3 — Para onde a cadeia vai no longo prazo?

Calcula a distribuição estacionária pi para Serra, Cachoeiro de Itapemirim e ES agregado por
três métodos numéricos independentes:
(i) Sistema linear (P^T - I) pi^T = 0 com condição de normalização;
(ii) Método das potências explícito a partir de e_1, e_4 e da distribuição uniforme (tol = 10^-12);
(iii) Autovetor à esquerda de lambda = 1 via decomposição espectral de P^T.
Determina o índice de primitividade k (menor k com P^k > 0) frente ao limite de Wielandt (n-1)^2 + 1 = 10,
e compara pi com a frequência empírica observada de ocupação de cada nível.
"""

from __future__ import annotations

import json
import pathlib
import sys
from typing import Any

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import etapa1, etapa2, markov  # noqa: E402


# [IA] Google Gemini (Carbon) – 2026-11-18 – Distribuição estacionária por 3 métodos, primitividade e ocupação empírica E3
def run(root: pathlib.Path = ROOT) -> dict[str, Any]:
    tab_dir = root / "results" / "tabelas"
    tab_dir.mkdir(parents=True, exist_ok=True)

    counts_map = etapa2.load_three_count_matrices(root)
    df_aud = pd.read_csv(root / "results" / "e1_auditoria.csv", dtype={"geocode": str})

    # Frequências empíricas de ocupação em cada nível (2015–2025)
    serra_row = df_aud[df_aud["geocode"] == etapa1.SERRA_CODE].iloc[0]
    cach_row = df_aud[df_aud["geocode"] == etapa1.CHOSEN_CODE].iloc[0]

    emp_occ = {
        "serra": np.array([serra_row[f"n_nivel_{s}"] for s in markov.STATES], dtype=np.float64)
        / float(serra_row["semanas_com_nivel"]),
        "cachoeiro": np.array([cach_row[f"n_nivel_{s}"] for s in markov.STATES], dtype=np.float64)
        / float(cach_row["semanas_com_nivel"]),
        "es": np.array([df_aud[f"n_nivel_{s}"].sum() for s in markov.STATES], dtype=np.float64)
        / float(df_aud["semanas_com_nivel"].sum()),
    }

    e1 = np.array([1.0, 0.0, 0.0, 0.0])
    e4 = np.array([0.0, 0.0, 0.0, 1.0])
    unif = np.array([0.25, 0.25, 0.25, 0.25])
    wielandt_bound = (4 - 1) ** 2 + 1  # 10

    rows_csv: list[dict[str, Any]] = []
    summary: dict[str, Any] = {"wielandt_bound": wielandt_bound}
    max_global_diff = 0.0
    all_ok = True

    for key in ["serra", "cachoeiro", "es"]:
        C = counts_map[key]
        P_hat, _ = markov.estimate_transition_matrix(C, alpha=0.0)

        pi_sys = markov.stationary_linear_system(P_hat)
        pi_pow_e1, it_e1, _ = markov.stationary_power_method(P_hat, e1, tol=1e-12)
        pi_pow_e4, it_e4, _ = markov.stationary_power_method(P_hat, e4, tol=1e-12)
        pi_pow_u, it_u, _ = markov.stationary_power_method(P_hat, unif, tol=1e-12)
        pi_eig = markov.stationary_left_eigenvector(P_hat)

        diffs = [
            float(np.sum(np.abs(pi_sys - pi_pow_e1))),
            float(np.sum(np.abs(pi_sys - pi_pow_e4))),
            float(np.sum(np.abs(pi_sys - pi_pow_u))),
            float(np.sum(np.abs(pi_sys - pi_eig))),
        ]
        max_diff = max(diffs)
        max_global_diff = max(max_global_diff, max_diff)

        residual_l1 = float(np.sum(np.abs(pi_sys @ P_hat - pi_sys)))
        k_prim = markov.primitivity_index(P_hat)
        emp = emp_occ[key]
        emp_l1_diff = float(np.sum(np.abs(pi_sys - emp)))

        ok_unit = (max_diff < 1e-10) and (residual_l1 < 1e-12) and (k_prim is not None and k_prim <= wielandt_bound)
        all_ok = all_ok and ok_unit

        for s_idx in range(4):
            rows_csv.append(
                {
                    "unidade": key,
                    "nivel": s_idx + 1,
                    "pi_sistema_linear": float(pi_sys[s_idx]),
                    "pi_potencias_e1": float(pi_pow_e1[s_idx]),
                    "pi_potencias_e4": float(pi_pow_e4[s_idx]),
                    "pi_potencias_unif": float(pi_pow_u[s_idx]),
                    "pi_autovetor_esq": float(pi_eig[s_idx]),
                    "freq_empirica": float(emp[s_idx]),
                    "desvio_pi_menos_emp": float(pi_sys[s_idx] - emp[s_idx]),
                    "iter_e1": it_e1,
                    "iter_e4": it_e4,
                    "iter_unif": it_u,
                    "residuo_l1": residual_l1,
                    "menor_k_primitivo": k_prim,
                }
            )

        summary[key] = {
            "pi_sys": pi_sys.tolist(),
            "pi_pow_e1": pi_pow_e1.tolist(),
            "pi_eig": pi_eig.tolist(),
            " empirical_freq": emp.tolist(),
            "empirical_freq": emp.tolist(),
            "l1_pi_vs_empirical": emp_l1_diff,
            "iter_e1": it_e1,
            "iter_e4": it_e4,
            "iter_unif": it_u,
            "max_method_diff_l1": max_diff,
            "residual_l1": residual_l1,
            "primitivity_k": k_prim,
        }
        del summary[key][" empirical_freq"]

    pd.DataFrame(rows_csv).to_csv(tab_dir / "e3_distribuicao_estacionaria.csv", index=False)
    summary["max_method_diff"] = max_global_diff
    summary["all_checks_passed"] = bool(all_ok)
    return summary
# [/IA]


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, ensure_ascii=False))

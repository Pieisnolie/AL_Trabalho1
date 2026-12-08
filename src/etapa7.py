"""
Etapa 7 — A matriz prevê bem o que não viu?

Treina P_treino estritamente com transições de 2015 a 2022 (zero vazamento de dados de 2023–2025)
e avalia previsões probabilísticas em 2023–2025 nos horizontes h in {1, 4, 8} semanas usando:
- Pontuação de Brier multicategoria;
- Pontuação logarítmica com piso de 10^-6.
Compara contra Persistência (p = e_{X_t}) e Climatologia (p = pi_treino) para Serra e Cachoeiro,
e produz o gráfico de 2024 da probabilidade prevista de nível 4 em h = 4 contra o nível observado.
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


# [IA] Google Gemini (Carbon) e OpenAI Codex (GPT-6.2 Sol) – 2026-11-18/19 – Validação fora da amostra 2023–2025, conferência de separação/potências, Brier/Log Score e gráfico E7
def evaluate_municipality_forecast(df_raw: pd.DataFrame) -> dict[str, Any]:
    # Separação temporal estrita:
    # Treino: semanas 2015–2022 (nenhuma transição cruza para 2023)
    aud_train = markov.prepare_and_audit_series(df_raw, 2015, 2022)
    C_train = markov.count_transitions_from_segments(aud_train.contiguous_segments)
    P_train, _ = markov.estimate_transition_matrix(C_train, alpha=0.0)
    pi_train = markov.stationary_linear_system(P_train)

    # Teste: semanas 2023–2025
    aud_test = markov.prepare_and_audit_series(df_raw, 2023, 2025)
    cal_test = markov.build_epi_calendar(2023, 2025)
    df_test = aud_test.cleaned_df.sort_values("SE").reset_index(drop=True)
    se_to_state = dict(zip(df_test["SE"].tolist(), df_test["nivel"].tolist()))
    se_to_date = dict(zip(df_test["SE"].tolist(), df_test["data_iniSE"].astype(str).tolist()))

    first_train_week = int(aud_train.cleaned_df["SE"].min())
    last_train_week = int(aud_train.cleaned_df["SE"].max())
    first_test_week = int(df_test["SE"].min())
    last_test_week = int(df_test["SE"].max())
    no_train_test_overlap = (
        2015 <= first_train_week // 100 <= last_train_week // 100 <= 2022
        and 2023 <= first_test_week // 100 <= last_test_week // 100 <= 2025
    )

    eye4 = np.eye(4, dtype=np.float64)
    horizons = [1, 4, 8]
    metrics_by_h: dict[int, dict[str, Any]] = {}
    prob_sum_ok = True

    series_2024_h4: list[dict[str, Any]] = []

    for h in horizons:
        P_h = markov.matrix_power_squaring(P_train, h)
        P_h_sequential = eye4.copy()
        for _ in range(h):
            P_h_sequential = P_h_sequential @ P_train
        power_diff = float(np.linalg.norm(P_h - P_h_sequential, ord=1))
        p_markov_list: list[np.ndarray] = []
        p_pers_list: list[np.ndarray] = []
        p_clim_list: list[np.ndarray] = []
        obs_list: list[int] = []

        for idx_t in range(len(cal_test) - h):
            se_t = cal_test[idx_t]
            se_target = cal_test[idx_t + h]
            if se_t in se_to_state and se_target in se_to_state:
                x_t = se_to_state[se_t]
                x_target = se_to_state[se_target]

                pm = eye4[x_t - 1] @ P_h
                pp = eye4[x_t - 1].copy()
                pc = pi_train.copy()

                p_markov_list.append(pm)
                p_pers_list.append(pp)
                p_clim_list.append(pc)
                obs_list.append(x_target)

                if h == 4 and (se_target // 100 == 2024):
                    series_2024_h4.append(
                        {
                            "se_origem": se_t,
                            "se_alvo": se_target,
                            "data_alvo": se_to_date[se_target][:10],
                            "nivel_origem": x_t,
                            "nivel_observado": x_target,
                            "prob_markov_nivel4": float(pm[3]),
                            "prob_clim_nivel4": float(pc[3]),
                        }
                    )

        arr_m = np.vstack(p_markov_list)
        arr_p = np.vstack(p_pers_list)
        arr_c = np.vstack(p_clim_list)
        arr_obs = np.array(obs_list, dtype=np.int64)

        row_sum_errs = {
            name: float(np.max(np.abs(arr.sum(axis=1) - 1.0)))
            for name, arr in (("markov", arr_m), ("persistencia", arr_p), ("climatologia", arr_c))
        }
        prob_sum_ok = prob_sum_ok and max(row_sum_errs.values()) <= 1e-12

        bs_m, ls_m = markov.brier_and_log_scores(arr_m, arr_obs, log_floor=1e-6)
        bs_p, ls_p = markov.brier_and_log_scores(arr_p, arr_obs, log_floor=1e-6)
        bs_c, ls_c = markov.brier_and_log_scores(arr_c, arr_obs, log_floor=1e-6)

        metrics_by_h[h] = {
            "n_forecasts": len(arr_obs),
            "power_diff_norm1": power_diff,
            "prob_row_sum_errors": row_sum_errs,
            "markov": {"brier": bs_m, "log": ls_m},
            "persistencia": {"brier": bs_p, "log": ls_p},
            "climatologia": {"brier": bs_c, "log": ls_c},
        }

    return {
        "n_train_transitions": int(C_train.sum()),
        "first_train_week": first_train_week,
        "last_train_week": last_train_week,
        "first_test_week": first_test_week,
        "last_test_week": last_test_week,
        "no_train_test_overlap": no_train_test_overlap,
        "P_train": P_train.tolist(),
        "pi_train": pi_train.tolist(),
        "prob_sum_ok": prob_sum_ok,
        "horizons": metrics_by_h,
        "series_2024_h4": series_2024_h4,
    }


def run(root: pathlib.Path = ROOT) -> dict[str, Any]:
    plot_utils.setup_bw_style()
    raw_dir = root / "data" / "raw"
    tab_dir = root / "results" / "tabelas"
    fig_dir = root / "results" / "figuras"
    tab_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    df_serra = pd.read_csv(raw_dir / f"{etapa1.SERRA_CODE}.csv")
    df_cach = pd.read_csv(raw_dir / f"{etapa1.CHOSEN_CODE}.csv")

    res_serra = evaluate_municipality_forecast(df_serra)
    res_cach = evaluate_municipality_forecast(df_cach)

    rows_csv: list[dict[str, Any]] = []
    for key, res in [("serra", res_serra), ("cachoeiro", res_cach)]:
        for h, h_dict in res["horizons"].items():
            for metodo in ["markov", "persistencia", "climatologia"]:
                rows_csv.append(
                    {
                        "unidade": key,
                        "horizonte_semanas": h,
                        "metodo": metodo,
                        "n_avaliacoes": h_dict["n_forecasts"],
                        "brier_score": h_dict[metodo]["brier"],
                        "log_score": h_dict[metodo]["log"],
                        "diff_Ptreino_h_norma1": h_dict["power_diff_norm1"] if metodo == "markov" else None,
                        "erro_max_soma_probabilidades": h_dict["prob_row_sum_errors"][metodo],
                    }
                )
    pd.DataFrame(rows_csv).to_csv(tab_dir / "e7_avaliacao_previsoes.csv", index=False)
    pd.DataFrame(res_serra["series_2024_h4"]).to_csv(tab_dir / "e7_previsao_2024_serra_h4.csv", index=False)

    # Figura E7: Probabilidade prevista de nível 4 em h = 4 e nível observado ao longo de 2024
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.2, 5.4), sharex=True)

    for ax, res, titulo in [
        (ax1, res_serra, "(a) Serra (3205002) — Previsão fora da amostra em 2024 ($h = 4$ semanas)"),
        (ax2, res_cach, "(b) Cachoeiro de Itapemirim (3201209) — Previsão fora da amostra em 2024 ($h = 4$ semanas)"),
    ]:
        df_24 = pd.DataFrame(res["series_2024_h4"])
        dates = pd.to_datetime(df_24["data_alvo"])
        prob4 = df_24["prob_markov_nivel4"].to_numpy()
        clim4 = df_24["prob_clim_nivel4"].iloc[0]
        obs_lvl = df_24["nivel_observado"].to_numpy()

        # Destaca faixas onde o nível observado foi 4
        for idx_d in range(len(dates)):
            if obs_lvl[idx_d] == 4:
                d0 = dates.iloc[idx_d]
                d1 = d0 + pd.Timedelta(days=7)
                ax.axvspan(d0, d1, color="#dcdcdc", alpha=0.85, zorder=0)

        ax.plot(
            dates,
            prob4,
            color="#111111",
            linestyle="-",
            marker="o",
            markersize=3.3,
            linewidth=1.25,
            label="Prob. prevista $\\hat{p}_{t,4}$ ($e_{X_{t-4}}\\hat{P}_{\\mathrm{treino}}^4$)",
            zorder=3,
        )
        ax.axhline(
            clim4,
            color="#555555",
            linestyle="--",
            linewidth=1.0,
            label=f"Climatologia de treino ($\\pi_{{\\mathrm{{treino}},4}} = {clim4:.3f}$)",
            zorder=2,
        )
        ax.set_ylim(-0.03, 1.03)
        ax.set_ylabel("Probabilidade nível 4")
        ax.set_title(titulo, fontsize=9.8)
        ax.grid(True)

        ax_r = ax.twinx()
        ax_r.step(
            dates,
            obs_lvl,
            where="post",
            color="#4a4a4a",
            linestyle=":",
            linewidth=1.2,
            label="Nível observado ($X_t$)",
        )
        ax_r.set_yticks([1, 2, 3, 4])
        ax_r.set_ylim(0.7, 4.35)
        ax_r.set_ylabel("Nível observado")

        # Legenda combinada
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax_r.get_legend_handles_labels()
        # Inclui legenda do sombreamento
        from matplotlib.patches import Patch
        shade_patch = Patch(facecolor="#dcdcdc", edgecolor="#888888", label="Semanas observadas em nível 4")
        ax.legend(h1 + h2 + [shade_patch], l1 + l2 + ["Semanas observadas em nível 4"], loc="upper right", fontsize=7.5, frameon=True, facecolor="white")

    ax2.set_xlabel("Data da semana epidemiológica alvo (2024)")
    fig.tight_layout()
    plot_utils.save_figure(fig, fig_dir, "fig_e7_previsao_2024")

    all_ok = all(
        res["prob_sum_ok"]
        and res["no_train_test_overlap"]
        and all(h["power_diff_norm1"] < 1e-10 for h in res["horizons"].values())
        for res in (res_serra, res_cach)
    )
    return {
        "all_checks_passed": all_ok,
        "serra": {k: v for k, v in res_serra.items() if k != "series_2024_h4"},
        "cachoeiro": {k: v for k, v in res_cach.items() if k != "series_2024_h4"},
    }
# [/IA]


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, ensure_ascii=False))

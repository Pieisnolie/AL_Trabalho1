"""
Testes automatizados obrigatórios (Seção 6 e Seção 11 do edital).

Cobre:
1. Todos os valores de conferência da Tabela 1 para P_ref com erro absoluto < 10^-6.
2. Concordância entre os métodos independentes de cada etapa (pi, P^n, M, N, G^2).
3. Propriedades fundamentais: P*1 = 1, fórmula de Kac (m_jj = 1/pi_j) e B*1 = 1.
4. Contagem de transições em série pequena construída à mão com lacuna, duplicata e SE 53.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import markov  # noqa: E402

from src import etapa7  # noqa: E402


# [IA] Google Gemini (Carbon), OpenAI Codex (GPT-6.2 Sol) e Antigravity – 2026-11-18/19 e 2026-12-08 – Suíte pytest para Tabela 1, propriedades (incl. P_hat*1=1) e série manual com lacuna
def test_tabela1_stationary_and_spectrum():
    P = markov.P_REF
    assert markov.is_stochastic(P, tol=1e-14)

    pi_sys = markov.stationary_linear_system(P)
    pi_pow, iters, _ = markov.stationary_power_method(P, np.array([1.0, 0.0, 0.0, 0.0]), tol=1e-12)
    pi_eig = markov.stationary_left_eigenvector(P)

    expected_pi = np.array([0.498970, 0.205954, 0.174125, 0.120951])
    assert np.max(np.abs(pi_sys - expected_pi)) < 1e-6
    assert np.max(np.abs(pi_sys - pi_pow)) < 1e-10
    assert np.max(np.abs(pi_sys - pi_eig)) < 1e-10
    assert iters > 0

    spec = markov.spectral_analysis(P)
    expected_eigs = np.array([1.0, 0.869971, 0.618816, 0.461213])
    assert np.max(np.abs(np.real(spec["eigenvalues"]) - expected_eigs)) < 1e-6
    assert abs(spec["half_life"] - 4.976086) < 1e-6
    assert spec["trace_err"] < 1e-12
    assert spec["det_err"] < 1e-12


def test_tabela1_primitivity_and_powers():
    P = markov.P_REF
    k_min = markov.primitivity_index(P)
    assert k_min == 2

    e1 = np.array([1.0, 0.0, 0.0, 0.0])
    P4_sq = markov.matrix_power_squaring(P, 4)
    P4_diag = markov.matrix_power_diagonalization(P, 4)
    assert np.max(np.abs(P4_sq - P4_diag)) < 1e-12

    e1_P4 = e1 @ P4_sq
    expected_e1_P4 = np.array([0.728667, 0.172331, 0.077617, 0.021385])
    assert np.max(np.abs(e1_P4 - expected_e1_P4)) < 1e-6

    pi = markov.stationary_linear_system(P)
    P20 = markov.matrix_power_squaring(P, 20)
    dist_l1 = float(np.sum(np.abs(e1 @ P20 - pi)))
    assert abs(dist_l1 - 0.045556) < 1e-6


def test_tabela1_first_passage_and_kac():
    P = markov.P_REF
    pi = markov.stationary_linear_system(P)
    M_sys = markov.mean_first_passage_systems(P)
    M_fund, _ = markov.mean_first_passage_fundamental(P, pi)

    assert np.max(np.abs(M_sys - M_fund)) < 1e-10
    assert abs(M_sys[0, 3] - 46.873065) < 1e-6  # m_14
    assert abs(M_sys[3, 0] - 17.035647) < 1e-6  # m_41

    expected_mjj = np.array([2.004128, 4.855455, 5.743011, 8.267802])
    assert np.max(np.abs(np.diag(M_sys) - expected_mjj)) < 1e-6
    # Fórmula de Kac exata até precisão de máquina
    assert np.max(np.abs(np.diag(M_sys) - (1.0 / pi))) < 1e-12


def test_tabela1_absorbing_chains_and_neumann():
    P = markov.P_REF

    # (a) Estado 4 absorvente, transientes {1, 2, 3}
    res_a = markov.absorbing_chain_analysis(P, transient_states=[1, 2, 3], absorbing_states=[4])
    expected_t = np.array([46.873065, 39.473684, 26.470588])
    expected_var = np.array([1788.363542, 1732.320352, 1427.271899])
    assert np.max(np.abs(res_a["t_mean"] - expected_t)) < 1e-6
    assert np.max(np.abs(res_a["t_var"] - expected_var)) < 1e-6

    # Soma parcial de Neumann converge monotonamente para N (como rho(Q) ~ 0.9776, em K=1500 o resíduo < 1e-11)
    err_100 = np.linalg.norm(res_a["N"] - markov.neumann_partial_sum(res_a["Q"], 100), ord=1)
    err_500 = np.linalg.norm(res_a["N"] - markov.neumann_partial_sum(res_a["Q"], 500), ord=1)
    err_1500 = np.linalg.norm(res_a["N"] - markov.neumann_partial_sum(res_a["Q"], 1500), ord=1)
    assert err_100 > err_500 > err_1500
    assert err_1500 < 1e-10

    # (b) Transientes {2, 3}, absorventes {1, 4}
    res_b = markov.absorbing_chain_analysis(P, transient_states=[2, 3], absorbing_states=[1, 4])
    B = res_b["B"]
    # Propriedade fundamental B * 1 = 1
    assert np.max(np.abs(B.sum(axis=1) - 1.0)) < 1e-14

    expected_B = np.array(
        [
            [0.742718, 0.257282],
            [0.461165, 0.538835],
        ]
    )
    assert np.max(np.abs(B - expected_B)) < 1e-6


def test_hand_crafted_series_with_gap_duplicate_and_se53():
    """Série construída à mão cobrindo:
    - Transição de fim de ano com SE 53 (202052 -> 202053 -> 202101);
    - Lacuna na SE 202103 (interrompe 202102 -> 202104, nenhuma transição deve cruzar a lacuna!);
    - Registro duplicado em 202101 (versão mais recente prevalece).
    """
    df_hand = pd.DataFrame(
        {
            "SE": [202052, 202053, 202101, 202101, 202102, 202104, 202105],
            "nivel": [1, 2, 999, 3, 4, 1, 2],  # em 202101: versão antiga tinha 999/1, versão nova tem 3
            "versao_modelo": [
                "2021-01-10",
                "2021-01-10",
                "2021-01-05",  # mais antiga -> descartada
                "2021-02-01",  # mais recente -> mantida (nível 3)
                "2021-02-01",
                "2021-02-01",
                "2021-02-01",
            ],
        }
    )
    # Em 202101 duplicado: testamos explicitamente dois níveis válidos diferentes (ex: 1 vs 3)
    df_hand.loc[2, "nivel"] = 1

    audit = markov.prepare_and_audit_series(df_hand, year_start=2020, year_end=2021)
    C = markov.count_transitions_from_segments(audit.contiguous_segments)

    # Semanas consecutivas observadas:
    # Segmento 1: 202052(1) -> 202053(2) -> 202101(3) -> 202102(4)  [3 transições: 1->2, 2->3, 3->4]
    # Lacuna em 202103! Portanto 4->1 NÃO é contada!
    # Segmento 2: 202104(1) -> 202105(2)                            [1 transição: 1->2]
    expected_C = np.zeros((4, 4), dtype=np.int64)
    expected_C[0, 1] = 2  # duas transições 1 -> 2
    expected_C[1, 2] = 1  # uma transição 2 -> 3
    expected_C[2, 3] = 1  # uma transição 3 -> 4

    assert audit.duplicate_rows == 1
    assert audit.valid_transitions == 4
    assert np.array_equal(C, expected_C)

    P_hat, _ = markov.estimate_transition_matrix(C, alpha=0.0)
    P_laplace, _ = markov.estimate_transition_matrix(C, alpha=0.5)
    assert markov.is_stochastic(P_hat, tol=1e-14)
    assert markov.is_stochastic(P_laplace, tol=1e-14)


def test_g2_two_independent_methods_agree():
    C_A = np.array([[120, 15, 2, 0], [18, 45, 9, 1], [3, 8, 25, 6], [0, 2, 9, 35]])
    C_B = np.array([[200, 10, 1, 0], [12, 20, 3, 0], [2, 5, 10, 2], [0, 1, 4, 12]])
    res = markov.likelihood_ratio_homogeneity(C_A, C_B)
    assert res["method_diff"] < 1e-12
    assert res["df"] == res["df_scipy"]
# [/IA]


# [IA] OpenAI Codex (GPT-6.2 Sol) – 2026-11-19 – Testes das conferências independentes das Etapas 4, 6 e 7
def test_spectrum_confirmation_includes_complex_eigenvalues():
    # P = (I + C)/2, com C uma permutação cíclica de quatro estados.
    cycle = np.roll(np.eye(4), 1, axis=1)
    spec = markov.spectral_analysis((np.eye(4) + cycle) / 2)

    expected = [1.0, 0.5 + 0.5j, 0.5 - 0.5j, 0.0]
    assert spec["spectrum_method_diff"] < 1e-10
    np.testing.assert_allclose(spec["eigenvalues_characteristic"], expected, rtol=0, atol=1e-10)


def test_absorption_moments_and_destination_from_survival_iteration():
    # Em cada passo: continua com probabilidade 1/2, absorve à esquerda com 1/8 e à direita com 3/8.
    # Logo T é geométrica de média 2 e variância 2, e os destinos têm probabilidades 1/4 e 3/4.
    res = markov.absorption_by_iteration(np.array([[0.5]]), np.array([[0.125, 0.375]]), 70)

    np.testing.assert_allclose(res["t_mean"], [2.0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(res["t_var"], [2.0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(res["B"], [[0.25, 0.75]], rtol=0, atol=1e-12)

def test_forecast_keeps_test_weeks_out_of_training_and_checks_each_power():
    history = pd.DataFrame(
        {
            "SE": [202247, 202248, 202249, 202250, 202251, 202252, *range(202301, 202311)],
            "nivel": [1, 2, 3, 4, 1, 1, *([1] * 10)],
            "data_iniSE": pd.date_range("2022-11-20", periods=16, freq="7D"),
        }
    )
    changed_test = history.copy()
    changed_test.loc[changed_test["SE"] >= 202301, "nivel"] = 4

    forecast = etapa7.evaluate_municipality_forecast(history)
    changed = etapa7.evaluate_municipality_forecast(changed_test)

    expected_P = [[0.5, 0.5, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0]]
    assert forecast["n_train_transitions"] == changed["n_train_transitions"] == 5
    np.testing.assert_array_equal(forecast["P_train"], expected_P)
    np.testing.assert_array_equal(changed["P_train"], expected_P)
    np.testing.assert_array_equal(forecast["pi_train"], changed["pi_train"])
    assert forecast["no_train_test_overlap"] and changed["no_train_test_overlap"]

    assert {h: result["n_forecasts"] for h, result in forecast["horizons"].items()} == {1: 9, 4: 6, 8: 2}
    assert forecast["horizons"][1]["markov"]["brier"] == pytest.approx(0.5)
    assert forecast["horizons"][1]["markov"]["log"] == pytest.approx(np.log(2))
    for result in forecast["horizons"].values():
        assert result["power_diff_norm1"] < 1e-12
# [/IA]
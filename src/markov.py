"""
Núcleo matemático e estatístico para Cadeias de Markov de tempo discreto (Tema A — 2026/2).

Implementa:
- Calendário epidemiológico brasileiro (SINAN / InfoDengue, semanas de domingo a sábado, SE 53).
- Auditoria de séries semanais, detecção de lacunas e duplicatas, contagem de transições válidas.
- Estimação por máxima verossimilhança (MLE), erros-padrão assintóticos e suavização de Laplace.
- Distribuição estacionária por 3 métodos independentes:
    (1) Sistema linear (P^T - I) pi^T = 0 com substituição pela condição de normalização (fatoração LU);
    (2) Método das potências explícito pi^(k+1) = pi^(k) P com parada em norma L1;
    (3) Decomposição espectral à esquerda (autovetor de P^T associado a lambda = 1).
- Índice de primitividade (menor k com P^k > 0) e cota de Wielandt.
- Espectro completo, meia-vida epidemiológica, diagonalização P = V Lambda V^-1,
  exponenciação binária explícita por quadrados sucessivos e número de condição kappa_1(V).
- Tempos médios de permanência, durações empíricas de corridas não censuradas,
  tempos médios de primeira passagem M por sistemas lineares 3x3 e pela matriz fundamental ergódica Z.
- Cadeias absorventes: matriz fundamental N = (I - Q)^-1, série parcial de Neumann,
  tempos médios e variâncias até absorção, probabilidades de absorção B = N R e episódios empíricos.
- Avaliação preditiva fora da amostra (Brier Score multicategoria e Log Score com piso 1e-6).
- Sazonalidade (teste G^2 de Anderson–Goodman por duas implementações independentes e matriz anual)
  e cadeia de Markov de 2ª ordem em espaço ampliado de 16 estados com comparação por BIC.
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize as sp_optimize
from scipy import stats as sp_stats

STATES = (1, 2, 3, 4)
N_STATES = 4

# Matriz de referência da Seção 6 (Tabela 1, p. 8 do edital)
P_REF = np.array(
    [
        [0.90, 0.08, 0.02, 0.00],
        [0.20, 0.65, 0.13, 0.02],
        [0.05, 0.15, 0.65, 0.15],
        [0.00, 0.05, 0.20, 0.75],
    ],
    dtype=np.float64,
)


# [IA] Google Gemini (Carbon) – 2026-11-18 – Calendário epidemiológico SINAN e auditoria de lacunas/duplicatas
def epi_year_start_sunday(year: int) -> dt.date:
    """Retorna o domingo inicial da SE 01 do ano epidemiológico brasileiro (SINAN).

    Pela convenção do Ministério da Saúde / OPAS, a SE 01 é a semana (domingo a sábado)
    que contém o dia 4 de janeiro (pelo menos 4 dias de janeiro).
    """
    jan4 = dt.date(year, 1, 4)
    days_since_sunday = (jan4.weekday() + 1) % 7
    return jan4 - dt.timedelta(days=days_since_sunday)


def epi_weeks_in_year(year: int) -> int:
    """Número exato de semanas epidemiológicas (52 ou 53) do ano."""
    start = epi_year_start_sunday(year)
    next_start = epi_year_start_sunday(year + 1)
    return (next_start - start).days // 7


def build_epi_calendar(year_start: int = 2015, year_end: int = 2025) -> list[int]:
    """Gera a sequência ordenada de códigos AAAASS esperados entre year_start e year_end."""
    calendar: list[int] = []
    for y in range(year_start, year_end + 1):
        n_weeks = epi_weeks_in_year(y)
        for w in range(1, n_weeks + 1):
            calendar.append(y * 100 + w)
    return calendar


def next_epi_week(se_code: int) -> int:
    """Retorna o código AAAASS imediatamente consecutivo no calendário epidemiológico."""
    y, w = divmod(int(se_code), 100)
    max_w = epi_weeks_in_year(y)
    if w < max_w:
        return y * 100 + (w + 1)
    return (y + 1) * 100 + 1


@dataclass
class SeriesAudit:
    expected_weeks: int
    total_raw_rows: int
    duplicate_rows: int
    unique_observed_weeks: int
    weeks_with_valid_level: int
    missing_weeks: int
    valid_transitions: int
    level_counts: dict[int, int]
    model_versions: list[str]
    cleaned_df: pd.DataFrame
    contiguous_segments: list[list[tuple[int, int]]]  # lista de segmentos [(SE, nivel), ...]


def prepare_and_audit_series(
    df_raw: pd.DataFrame,
    year_start: int = 2015,
    year_end: int = 2025,
) -> SeriesAudit:
    """Limpa duplicatas, alinha ao calendário epidemiológico e extrai segmentos contíguos sem lacunas.

    Critério documentado para duplicatas (mesma SE e mesmo município):
    ordena por SE crescente e versao_modelo decrescente (mantendo a revisão mais recente do InfoDengue).
    """
    expected_cal = build_epi_calendar(year_start, year_end)
    expected_set = set(expected_cal)

    df = df_raw.copy()
    df["SE"] = pd.to_numeric(df["SE"], errors="coerce")
    df = df[df["SE"].notna()].copy()
    df["SE"] = df["SE"].astype(int)
    df = df[df["SE"].isin(expected_set)].copy()

    total_raw_in_range = len(df)

    if "versao_modelo" in df.columns:
        df["_ver_sort"] = df["versao_modelo"].fillna("").astype(str)
        df = df.sort_values(by=["SE", "_ver_sort"], ascending=[True, False], kind="mergesort")
    else:
        df = df.sort_values(by=["SE"], ascending=True, kind="mergesort")

    dup_count = int(df.duplicated(subset=["SE"], keep="first").sum())
    df_unique = df.drop_duplicates(subset=["SE"], keep="first").sort_values("SE").reset_index(drop=True)
    if "_ver_sort" in df_unique.columns:
        df_unique = df_unique.drop(columns=["_ver_sort"])

    unique_obs = len(df_unique)

    # Nível válido pertence a {1, 2, 3, 4}
    nivel_num = pd.to_numeric(df_unique["nivel"], errors="coerce")
    valid_mask = nivel_num.isin(STATES)
    df_valid = df_unique[valid_mask].copy()
    df_valid["nivel"] = nivel_num[valid_mask].astype(int)

    weeks_with_level = len(df_valid)
    missing_weeks = len(expected_cal) - weeks_with_level

    level_counts = {s: int((df_valid["nivel"] == s).sum()) for s in STATES}

    versions: list[str] = []
    if "versao_modelo" in df_unique.columns:
        versions = sorted(df_unique["versao_modelo"].dropna().astype(str).unique().tolist())

    # Construção dos segmentos estritamente consecutivos no calendário epidemiológico
    se_to_level = dict(zip(df_valid["SE"].tolist(), df_valid["nivel"].tolist()))
    segments: list[list[tuple[int, int]]] = []
    current_seg: list[tuple[int, int]] = []

    for se in expected_cal:
        if se in se_to_level:
            current_seg.append((se, se_to_level[se]))
        else:
            if current_seg:
                segments.append(current_seg)
                current_seg = []
    if current_seg:
        segments.append(current_seg)

    valid_transitions = sum(max(0, len(seg) - 1) for seg in segments)

    return SeriesAudit(
        expected_weeks=len(expected_cal),
        total_raw_rows=total_raw_in_range,
        duplicate_rows=dup_count,
        unique_observed_weeks=unique_obs,
        weeks_with_valid_level=weeks_with_level,
        missing_weeks=missing_weeks,
        valid_transitions=valid_transitions,
        level_counts=level_counts,
        model_versions=versions,
        cleaned_df=df_valid.reset_index(drop=True),
        contiguous_segments=segments,
    )


def count_transitions_from_segments(
    segments: list[list[tuple[int, int]]],
    n_states: int = N_STATES,
) -> np.ndarray:
    """Conta transições válidas C = (n_ij) apenas entre semanas epidemiológicas consecutivas."""
    C = np.zeros((n_states, n_states), dtype=np.int64)
    for seg in segments:
        for k in range(len(seg) - 1):
            se_curr, x_curr = seg[k]
            se_next, x_next = seg[k + 1]
            assert next_epi_week(se_curr) == se_next, f"Transição inválida entre {se_curr} e {se_next}"
            C[x_curr - 1, x_next - 1] += 1
    return C


def count_transitions_series(se_list: list[int], levels: list[int | float | None]) -> np.ndarray:
    """Utilitário direto para contar transições de uma série arbitrária (SE, nivel), respeitando lacunas."""
    df_tmp = pd.DataFrame({"SE": se_list, "nivel": levels})
    y_min = min(se // 100 for se in se_list)
    y_max = max(se // 100 for se in se_list)
    audit = prepare_and_audit_series(df_tmp, year_start=y_min, year_end=y_max)
    return count_transitions_from_segments(audit.contiguous_segments)
# [/IA]


# [IA] Google Gemini (Carbon) – 2026-11-18 – Estimação MLE, suavização de Laplace, estacionária (3 métodos) e primitividade
def estimate_transition_matrix(
    C: np.ndarray,
    alpha: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Estima P_hat (MLE quando alpha=0; Laplace quando alpha>0) e erros-padrão assintóticos.

    Retorna (P_hat, SE_matrix), onde SE_ij = sqrt(p_hat_ij * (1 - p_hat_ij) / n_i).
    """
    C_f = np.asarray(C, dtype=np.float64)
    n_states = C_f.shape[0]
    row_sums = C_f.sum(axis=1, keepdims=True)
    denom = row_sums + n_states * alpha
    P_hat = np.zeros_like(C_f)
    SE = np.zeros_like(C_f)

    for i in range(n_states):
        if denom[i, 0] > 0:
            P_hat[i, :] = (C_f[i, :] + alpha) / denom[i, 0]
        else:
            P_hat[i, i] = 1.0
        n_i = row_sums[i, 0]
        if n_i > 0:
            SE[i, :] = np.sqrt(np.maximum(0.0, P_hat[i, :] * (1.0 - P_hat[i, :])) / n_i)
    return P_hat, SE


def is_stochastic(P: np.ndarray, tol: float = 1e-12) -> bool:
    P = np.asarray(P, dtype=np.float64)
    non_neg = bool(np.all(P >= -tol))
    row_ones = bool(np.max(np.abs(P.sum(axis=1) - 1.0)) <= tol)
    return non_neg and row_ones


def stationary_linear_system(P: np.ndarray) -> np.ndarray:
    """Método (i): Resolve (P^T - I) pi^T = 0 substituindo a última equação por sum(pi) = 1."""
    P = np.asarray(P, dtype=np.float64)
    n = P.shape[0]
    A = P.T - np.eye(n, dtype=np.float64)
    b = np.zeros(n, dtype=np.float64)
    A[-1, :] = 1.0
    b[-1] = 1.0
    pi = np.linalg.solve(A, b)
    return pi


def stationary_power_method(
    P: np.ndarray,
    pi0: np.ndarray,
    tol: float = 1e-12,
    max_iter: int = 100_000,
) -> tuple[np.ndarray, int, list[float]]:
    """Método (ii): Iteração explícita pi^(k+1) = pi^(k) P até ||pi^(k+1) - pi^(k)||_1 < tol."""
    P = np.asarray(P, dtype=np.float64)
    pi_curr = np.asarray(pi0, dtype=np.float64).copy()
    pi_curr = pi_curr / pi_curr.sum()
    diffs: list[float] = []

    for k in range(1, max_iter + 1):
        pi_next = pi_curr @ P
        diff_l1 = float(np.sum(np.abs(pi_next - pi_curr)))
        diffs.append(diff_l1)
        pi_curr = pi_next
        if diff_l1 < tol:
            return pi_curr, k, diffs
    raise RuntimeError(f"Método das potências não convergiu em {max_iter} iterações (último diff={diffs[-1]:.3e})")


def stationary_left_eigenvector(P: np.ndarray) -> np.ndarray:
    """Método (iii): Decomposição espectral de P^T, extraindo o autovetor real de lambda = 1."""
    P = np.asarray(P, dtype=np.float64)
    vals, vecs = np.linalg.eig(P.T)
    idx = int(np.argmin(np.abs(vals - 1.0)))
    v = np.real(vecs[:, idx])
    if v.sum() < 0:
        v = -v
    pi = v / np.sum(v)
    return pi


def primitivity_index(P: np.ndarray, max_k: int | None = None) -> int | None:
    """Encontra o menor inteiro k >= 1 tal que P^k > 0 entrada a entrada (primitividade).

    Usa aritmética booleana exata do suporte de P em paralelo a P^k para evitar falso positivo numérico.
    """
    P = np.asarray(P, dtype=np.float64)
    n = P.shape[0]
    wielandt = (n - 1) ** 2 + 1
    limit = max_k if max_k is not None else max(wielandt * 2, 20)

    B_step = (P > 0.0).astype(np.int64)
    B_pow = B_step.copy()
    for k in range(1, limit + 1):
        if np.all(B_pow > 0):
            return k
        B_pow = (B_pow @ B_step > 0).astype(np.int64)
    return None
# [/IA]


# [IA] Google Gemini (Carbon) e OpenAI Codex (GPT-6.2 Sol) – 2026-11-18/19 – Espectro, conferência pelo polinômio característico, meia-vida e potências
def spectral_analysis(P: np.ndarray) -> dict[str, Any]:
    """Calcula autovalores ordenados por módulo, |lambda_2|, meia-vida e condicionamento de V."""
    P = np.asarray(P, dtype=np.float64)
    vals, vecs = np.linalg.eig(P)
    # Ordena por módulo decrescente; em caso de empate (conjugados), parte imaginária decrescente
    order = sorted(range(len(vals)), key=lambda i: (- abs(vals[i]), -vals[i].real, -vals[i].imag))
    vals_sorted = vals[order]
    V = vecs[:, order]
    V_inv = np.linalg.inv(V)

    lam2_abs = float(np.abs(vals_sorted[1]))
    half_life = float(math.log(0.5) / math.log(lam2_abs)) if 0.0 < lam2_abs < 1.0 else math.inf

    # Norma matricial 1 induzida: max_j sum_i |v_ij|
    norm1_V = float(np.linalg.norm(V, ord=1))
    norm1_Vinv = float(np.linalg.norm(V_inv, ord=1))
    kappa1_V = norm1_V * norm1_Vinv

    trace_err = float(abs(np.sum(vals_sorted) - np.trace(P)))
    det_err = float(abs(np.prod(vals_sorted) - np.linalg.det(P)))

    # Faddeev–LeVerrier calcula os coeficientes por traços sem usar os autovalores de P.
    identity = np.eye(P.shape[0], dtype=np.float64)
    auxiliary = identity
    coefficients = [1.0]
    for degree in range(1, P.shape[0] + 1):
        product = P @ auxiliary
        coefficient = -np.trace(product) / degree
        coefficients.append(coefficient)
        auxiliary = product + coefficient * identity

    roots = np.roots(coefficients)
    distances = np.abs(vals_sorted[:, None] - roots[None, :])
    _, root_order = sp_optimize.linear_sum_assignment(distances)
    roots_matched = roots[root_order]
    spectrum_method_diff = float(np.max(np.abs(vals_sorted - roots_matched)))

    return {
        "eigenvalues": vals_sorted,
        "eigenvalues_characteristic": roots_matched,
        "spectrum_method_diff": spectrum_method_diff,
        "moduli": np.abs(vals_sorted),
        "lambda2_abs": lam2_abs,
        "half_life": half_life,
        "V": V,
        "V_inv": V_inv,
        "kappa1_V": kappa1_V,
        "trace_err": trace_err,
        "det_err": det_err,
        "has_complex": bool(np.any(np.abs(np.imag(vals_sorted)) > 1e-12)),
    }


def matrix_power_squaring(P: np.ndarray, exp: int) -> np.ndarray:
    """Exponenciação explícita por quadrados sucessivos (binary exponentiation) em O(log exp) produtos."""
    if exp < 0:
        raise ValueError("Expoente deve ser não negativo.")
    P = np.asarray(P, dtype=np.float64)
    n = P.shape[0]
    result = np.eye(n, dtype=np.float64)
    base = P.copy()
    e = int(exp)
    while e > 0:
        if e & 1:
            result = result @ base
        base = base @ base
        e >>= 1
    return result


def matrix_power_diagonalization(P: np.ndarray, exp: int) -> np.ndarray:
    """Calcula P^exp via V * Lambda^exp * V^-1."""
    spec = spectral_analysis(P)
    V = spec["V"]
    V_inv = spec["V_inv"]
    lam_pow = np.diag(spec["eigenvalues"] ** exp)
    P_pow_complex = V @ lam_pow @ V_inv
    return np.real_if_close(P_pow_complex, tol=1e8).astype(np.float64)
# [/IA]


# [IA] Google Gemini (Carbon) e OpenAI Codex (GPT-6.2 Sol) – 2026-11-18/19 – Primeira passagem (2 métodos), corridas, absorção e conferência iterativa
def mean_first_passage_systems(P: np.ndarray) -> np.ndarray:
    """Calcula M = (m_ij) resolvendo n sistemas lineares (n-1)x(n-1) e m_jj = 1 + sum_{k!=j} p_jk m_kj."""
    P = np.asarray(P, dtype=np.float64)
    n = P.shape[0]
    M = np.zeros((n, n), dtype=np.float64)

    for j in range(n):
        others = [i for i in range(n) if i != j]
        P_sub = P[np.ix_(others, others)]
        A = np.eye(n - 1, dtype=np.float64) - P_sub
        rhs = np.ones(n - 1, dtype=np.float64)
        m_others = np.linalg.solve(A, rhs)
        for idx_sub, i in enumerate(others):
            M[i, j] = m_others[idx_sub]
        M[j, j] = 1.0 + float(P[j, others] @ m_others)
    return M


def mean_first_passage_fundamental(P: np.ndarray, pi: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Calcula M pela matriz fundamental ergódica Z = (I - P + 1*pi)^-1 (Kemeny & Snell, 1960)."""
    P = np.asarray(P, dtype=np.float64)
    n = P.shape[0]
    if pi is None:
        pi = stationary_linear_system(P)
    ones_pi = np.ones((n, 1), dtype=np.float64) @ pi.reshape(1, n)
    Z = np.linalg.inv(np.eye(n, dtype=np.float64) - P + ones_pi)
    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            if i == j:
                M[i, j] = 1.0 / pi[j]
            else:
                M[i, j] = (Z[j, j] - Z[i, j]) / pi[j]
    return M, Z


def extract_uncensored_runs(segments: list[list[tuple[int, int]]]) -> dict[str, Any]:
    """Extrai durações de corridas não censuradas pelo início, pelo fim ou por lacunas."""
    uncensored: dict[int, list[int]] = {s: [] for s in STATES}
    censored_counts: dict[int, int] = {s: 0 for s in STATES}

    for seg in segments:
        if not seg:
            continue
        runs: list[tuple[int, int]] = []
        curr_s = seg[0][1]
        curr_len = 1
        for _, s in seg[1:]:
            if s == curr_s:
                curr_len += 1
            else:
                runs.append((curr_s, curr_len))
                curr_s = s
                curr_len = 1
        runs.append((curr_s, curr_len))

        # Primeira e última corrida do segmento são censuradas (início/fim ou adjacentes a lacuna)
        if len(runs) == 1:
            censored_counts[runs[0][0]] += 1
        else:
            censored_counts[runs[0][0]] += 1
            censored_counts[runs[-1][0]] += 1
            for s_run, d_run in runs[1:-1]:
                uncensored[s_run].append(d_run)

    return {"uncensored": uncensored, "censored_counts": censored_counts}


def empirical_first_passage_times(
    segments: list[list[tuple[int, int]]],
    source: int,
    target: int,
) -> dict[str, Any]:
    """Calcula tempos empíricos de primeira passagem de `source` para `target` dentro de segmentos sem lacunas.

    Retorna duas métricas transparentes:
    - `all_visits`: para cada semana t com X_t = source, o menor k >= 1 com X_{t+k} = target (não censurado).
    - `renewal_episodes`: passagens disjuntas (após atingir target, aguarda próxima visita a source).
    """
    all_visits: list[int] = []
    censored_visits = 0
    renewal_episodes: list[int] = []
    censored_episodes = 0

    for seg in segments:
        states = [s for _, s in seg]
        L = len(states)
        # 1) Todas as visitas X_t = source
        for t in range(L):
            if states[t] == source:
                found = False
                for u in range(t + 1, L):
                    if states[u] == target:
                        all_visits.append(u - t)
                        found = True
                        break
                if not found:
                    censored_visits += 1

        # 2) Episódios disjuntos (renovação)
        t = 0
        while t < L:
            if states[t] == source:
                found = False
                for u in range(t + 1, L):
                    if states[u] == target:
                        renewal_episodes.append(u - t)
                        t = u + 1
                        found = True
                        break
                if not found:
                    censored_episodes += 1
                    break
            else:
                t += 1

    return {
        "all_visits": all_visits,
        "censored_visits": censored_visits,
        "renewal_episodes": renewal_episodes,
        "censored_episodes": censored_episodes,
    }


def absorbing_chain_analysis(
    P: np.ndarray,
    transient_states: list[int],
    absorbing_states: list[int],
) -> dict[str, Any]:
    """Análise completa de cadeia absorvente (estados numerados em 1..n).

    Retorna Q, R, N = (I - Q)^-1, tempo médio t = N*1, variância Var = (2N - I)t - t o t,
    desvio-padrão std e probabilidades de absorção B = N*R.
    """
    P = np.asarray(P, dtype=np.float64)
    t_idx = [s - 1 for s in transient_states]
    a_idx = [s - 1 for s in absorbing_states]

    Q = P[np.ix_(t_idx, t_idx)]
    R = P[np.ix_(t_idx, a_idx)]
    m = len(t_idx)
    I_m = np.eye(m, dtype=np.float64)
    N = np.linalg.inv(I_m - Q)
    ones = np.ones(m, dtype=np.float64)
    t_mean = N @ ones
    var_t = (2.0 * N - I_m) @ t_mean - (t_mean * t_mean)
    var_t = np.maximum(0.0, var_t)
    std_t = np.sqrt(var_t)
    B = N @ R

    return {
        "transient_states": transient_states,
        "absorbing_states": absorbing_states,
        "Q": Q,
        "R": R,
        "N": N,
        "t_mean": t_mean,
        "t_var": var_t,
        "t_std": std_t,
        "B": B,
    }


def neumann_partial_sum(Q: np.ndarray, K: int) -> np.ndarray:
    """Soma parcial da série de Neumann S_K = sum_{k=0}^K Q^k."""
    Q = np.asarray(Q, dtype=np.float64)
    m = Q.shape[0]
    S = np.eye(m, dtype=np.float64)
    Q_pow = np.eye(m, dtype=np.float64)
    for _ in range(1, K + 1):
        Q_pow = Q_pow @ Q
        S = S + Q_pow
    return S


def absorption_by_iteration(Q: np.ndarray, R: np.ndarray, K: int) -> dict[str, np.ndarray]:
    """Aproxima os momentos de T e as probabilidades de absorção até o passo K + 1."""
    live = np.eye(Q.shape[0], dtype=np.float64)
    mean = np.zeros(Q.shape[0], dtype=np.float64)
    second_moment = np.zeros_like(mean)
    B = np.zeros_like(R, dtype=np.float64)

    for k in range(K + 1):
        # A linha i de live contém as probabilidades ainda transientes no passo k, partindo de i.
        survival = live.sum(axis=1)
        mean += survival
        second_moment += (2 * k + 1) * survival
        B += live @ R
        live = live @ Q

    return {"t_mean": mean, "t_var": second_moment - mean**2, "B": B}


def empirical_yellow_escalation_episodes(segments: list[list[tuple[int, int]]]) -> dict[str, Any]:
    """Etapa 6(c): Episódios que começam na entrada em 2 vindo de 1 e terminam na 1ª visita a 1 ou 4."""
    outcomes: list[dict[str, Any]] = []
    censored = 0

    for seg in segments:
        L = len(seg)
        i = 1
        while i < L:
            se_prev, s_prev = seg[i - 1]
            se_curr, s_curr = seg[i]
            if s_prev == 1 and s_curr == 2:
                # Início de episódio em i
                finished = False
                for j in range(i + 1, L):
                    se_end, s_end = seg[j]
                    if s_end in (1, 4):
                        outcomes.append(
                            {
                                "se_start": se_curr,
                                "se_end": se_end,
                                "duration": j - i,
                                "ended_in": s_end,
                            }
                        )
                        i = j + 1
                        finished = True
                        break
                if not finished:
                    censored += 1
                    break
            else:
                i += 1

    n_total = len(outcomes)
    n_red = sum(1 for ep in outcomes if ep["ended_in"] == 4)
    n_green = sum(1 for ep in outcomes if ep["ended_in"] == 1)

    if n_total > 0:
        prop_red = n_red / n_total
        ci_exact = sp_stats.binomtest(n_red, n_total).proportion_ci(confidence_level=0.95, method="exact")
        ci_wilson = sp_stats.binomtest(n_red, n_total).proportion_ci(confidence_level=0.95, method="wilson")
        ci_low, ci_high = float(ci_exact.low), float(ci_exact.high)
        w_low, w_high = float(ci_wilson.low), float(ci_wilson.high)
    else:
        prop_red = float("nan")
        ci_low = ci_high = w_low = w_high = float("nan")

    return {
        "n_episodes": n_total,
        "n_ended_4": n_red,
        "n_ended_1": n_green,
        "censored_episodes": censored,
        "prop_ended_4": prop_red,
        "ci95_exact": (ci_low, ci_high),
        "ci95_wilson": (w_low, w_high),
        "episodes": outcomes,
    }
# [/IA]


# [IA] Google Gemini (Carbon) – 2026-11-18 – Avaliação preditiva (Brier/Log Score), teste G^2 e cadeia de 2ª ordem
def brier_and_log_scores(
    probs: np.ndarray,
    observed_states: np.ndarray,
    log_floor: float = 1e-6,
) -> tuple[float, float]:
    """Calcula pontuação de Brier multicategoria e pontuação logarítmica com piso 10^-6.

    `probs`: array (T, 4) onde cada linha soma 1.
    `observed_states`: array (T,) com valores em {1, 2, 3, 4}.
    """
    probs = np.asarray(probs, dtype=np.float64)
    obs_idx = np.asarray(observed_states, dtype=np.int64) - 1
    T = len(obs_idx)
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(T), obs_idx] = 1.0

    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))
    p_obs = probs[np.arange(T), obs_idx]
    p_floored = np.maximum(p_obs, log_floor)
    log_score = float(-np.mean(np.log(p_floored)))
    return brier, log_score


def likelihood_ratio_homogeneity(C_A: np.ndarray, C_B: np.ndarray) -> dict[str, Any]:
    """Etapa 8(a): Estatística de razão de verossimilhança G^2 (Anderson & Goodman, 1957) por 2 métodos."""
    C_A = np.asarray(C_A, dtype=np.float64)
    C_B = np.asarray(C_B, dtype=np.float64)
    C_tot = C_A + C_B
    P_A, _ = estimate_transition_matrix(C_A)
    P_B, _ = estimate_transition_matrix(C_B)
    P_tot, _ = estimate_transition_matrix(C_tot)

    # Implementação 1: soma analítica direta
    g2_direct = 0.0
    for C_s, P_s in ((C_A, P_A), (C_B, P_B)):
        mask = C_s > 0
        g2_direct += 2.0 * float(np.sum(C_s[mask] * np.log(P_s[mask] / P_tot[mask])))

    df_total = 0
    c_per_row: list[int] = []
    for i in range(C_tot.shape[0]):
        c_i = int(np.sum(C_tot[i, :] > 0))
        c_per_row.append(c_i)
        if c_i > 1 and C_A[i, :].sum() > 0 and C_B[i, :].sum() > 0:
            df_total += c_i - 1

    # Implementação 2 independente: tabelas de contingência linha a linha via scipy.stats.chi2_contingency
    g2_scipy = 0.0
    df_scipy = 0
    for i in range(C_tot.shape[0]):
        pos_cols = np.where(C_tot[i, :] > 0)[0]
        if len(pos_cols) > 1 and C_A[i, pos_cols].sum() > 0 and C_B[i, pos_cols].sum() > 0:
            table_i = np.vstack([C_A[i, pos_cols], C_B[i, pos_cols]])
            stat_i, _, dof_i, _ = sp_stats.chi2_contingency(
                table_i, lambda_="log-likelihood", correction=False
            )
            g2_scipy += float(stat_i)
            df_scipy += int(dof_i)

    crit_95 = float(sp_stats.chi2.ppf(0.95, df_total))
    p_value = float(sp_stats.chi2.sf(g2_direct, df_total))

    return {
        "G2_direct": g2_direct,
        "G2_scipy": g2_scipy,
        "method_diff": abs(g2_direct - g2_scipy),
        "df": df_total,
        "df_scipy": df_scipy,
        "c_per_row": c_per_row,
        "chi2_crit_95": crit_95,
        "p_value": p_value,
        "reject_H0_95": bool(g2_direct > crit_95),
    }


def second_order_markov_analysis(segments: list[list[tuple[int, int]]]) -> dict[str, Any]:
    """Etapa 8(b): Cadeia de 2ª ordem em 16 estados (X_{t-1}, X_t) -> (X_t, X_{t+1}) e comparação por BIC."""
    # Contagem de triplas consecutivas (i, j, k)
    C3 = np.zeros((N_STATES, N_STATES, N_STATES), dtype=np.int64)
    for seg in segments:
        for t in range(1, len(seg) - 1):
            i = seg[t - 1][1] - 1
            j = seg[t][1] - 1
            k = seg[t + 1][1] - 1
            C3[i, j, k] += 1

    n_triples = int(C3.sum())
    # Contagem marginal de pares sobre a MESMA amostra efetiva de n_triples transições (X_t -> X_{t+1})
    C2_same = C3.sum(axis=0)  # (j, k)
    P1_same, _ = estimate_transition_matrix(C2_same)

    # Também matriz de 1ª ordem na série completa para referência
    C2_full = count_transitions_from_segments(segments)
    P1_full, _ = estimate_transition_matrix(C2_full)

    # Construção da matriz 16x16 nos pares ordenados (0,0), (0,1), ..., (3,3) -> índice s = 4*i + j
    P16 = np.zeros((16, 16), dtype=np.float64)
    unobserved_pairs: list[tuple[int, int]] = []
    for i in range(N_STATES):
        for j in range(N_STATES):
            row_idx = 4 * i + j
            n_ij = int(C3[i, j, :].sum())
            if n_ij > 0:
                for k in range(N_STATES):
                    col_idx = 4 * j + k
                    P16[row_idx, col_idx] = C3[i, j, k] / n_ij
            else:
                # Par (i,j) nunca observado: usa probabilidades de 1ª ordem p_{jk} respeitando (i,j)->(j,k)
                unobserved_pairs.append((i + 1, j + 1))
                for k in range(N_STATES):
                    col_idx = 4 * j + k
                    P16[row_idx, col_idx] = P1_full[j, k]

    # Verificação estrutural: P16[4*i+j, 4*j'+k] == 0 sempre que j' != j
    structural_ok = True
    for r in range(16):
        _, j = divmod(r, 4)
        for c in range(16):
            j_prime, _ = divmod(c, 4)
            if j_prime != j and abs(P16[r, c]) > 0.0:
                structural_ok = False

    stochastic_ok = is_stochastic(P16, tol=1e-12)

    # Log-verossimilhanças sobre as n_triples observações comparáveis
    ll_order2 = 0.0
    ll_order1 = 0.0
    for i in range(N_STATES):
        for j in range(N_STATES):
            for k in range(N_STATES):
                n_ijk = int(C3[i, j, k])
                if n_ijk > 0:
                    p_ijk = P16[4 * i + j, 4 * j + k]
                    ll_order2 += n_ijk * math.log(p_ijk)
                    ll_order1 += n_ijk * math.log(P1_same[j, k])

    # Parâmetros livres no modelo irrestrito: k1 = 4*(4-1) = 12; k2 = 16*(4-1) = 48
    # Também registramos k restrito aos estados visitados com n_ij > 0: m_vis * (4 - 1)
    k1_full = N_STATES * (N_STATES - 1)  # 12
    k2_full = (N_STATES * N_STATES) * (N_STATES - 1)  # 48
    n_visited_pairs = sum(1 for i in range(N_STATES) for j in range(N_STATES) if C3[i, j, :].sum() > 0)
    k2_visited = n_visited_pairs * (N_STATES - 1)

    bic1_full = -2.0 * ll_order1 + k1_full * math.log(n_triples)
    bic2_full = -2.0 * ll_order2 + k2_full * math.log(n_triples)
    bic2_visited = -2.0 * ll_order2 + k2_visited * math.log(n_triples)

    g2_order = 2.0 * (ll_order2 - ll_order1)
    df_order_full = k2_full - k1_full  # 36
    df_order_visited = max(1, k2_visited - k1_full)
    pval_order_visited = float(sp_stats.chi2.sf(g2_order, df_order_visited))

    # Distribuição estacionária de P16 (autovetor à esquerda + método das potências)
    pi16_eig = stationary_left_eigenvector(P16)
    u16 = np.full(16, 1.0 / 16.0, dtype=np.float64)
    pi16_pow, iter16, _ = stationary_power_method(P16, u16, tol=1e-12, max_iter=200_000)

    # Marginal em X_t (segunda coordenada j do par (i, j)) e também em X_{t-1} (devem coincidir por estacionariedade!)
    marginal_Xt = np.zeros(N_STATES, dtype=np.float64)
    marginal_Xprev = np.zeros(N_STATES, dtype=np.float64)
    for i in range(N_STATES):
        for j in range(N_STATES):
            marginal_Xt[j] += pi16_pow[4 * i + j]
            marginal_Xprev[i] += pi16_pow[4 * i + j]

    return {
        "n_triples": n_triples,
        "C3": C3,
        "P16": P16,
        "unobserved_pairs": unobserved_pairs,
        "n_visited_pairs": n_visited_pairs,
        "structural_ok": structural_ok,
        "stochastic_ok": stochastic_ok,
        "ll_order1": ll_order1,
        "ll_order2": ll_order2,
        "k1_full": k1_full,
        "k2_full": k2_full,
        "k2_visited": k2_visited,
        "bic1_full": bic1_full,
        "bic2_full": bic2_full,
        "bic2_visited": bic2_visited,
        "G2_1vs2": g2_order,
        "df_full": df_order_full,
        "df_visited": df_order_visited,
        "pval_visited": pval_order_visited,
        "pi16": pi16_pow,
        "pi16_method_diff": float(np.sum(np.abs(pi16_pow - pi16_eig))),
        "pi16_iters": iter16,
        "marginal_Xt": marginal_Xt,
        "marginal_consistency_diff": float(np.sum(np.abs(marginal_Xt - marginal_Xprev))),
    }
# [/IA]

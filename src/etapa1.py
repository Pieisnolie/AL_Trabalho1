"""
Etapa 1 — Os dados contam a história que pensamos?

Auditoria completa dos 78 municípios capixabas (2015–2025), verificação de integridade SHA-256,
conferência cruzada com os Canais 2 e 3, seleção fundamentada do segundo município
(Cachoeiro de Itapemirim, 3201209) e geração da série temporal de Serra e do mapa de calor estadual.
"""

from __future__ import annotations

import hashlib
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

from src import markov, plot_utils  # noqa: E402

SERRA_CODE = "3205002"
CHOSEN_CODE = "3201209"  # Cachoeiro de Itapemirim (polo da Região de Saúde Sul)
FIRST_TRY_CODE = "3201902"  # Domingos Martins (Região Serrana — avaliado primeiro para contraste climático)
PORTAL_LEVELS = {"verde": 1, "amarelo": 2, "laranja": 3, "vermelho": 4}


# [IA] Google Gemini (Carbon) – 2026-11-18 – Leitura do Censo 2022 e verificação de integridade SHA-256
def load_censo2022_pop(raw_dir: pathlib.Path) -> dict[str, int]:
    data = json.loads((raw_dir / "ibge_censo2022_pop_es.json").read_text(encoding="utf-8"))
    series = data[0]["resultados"][0]["series"]
    pop_map: dict[str, int] = {}
    for item in series:
        gid = str(item["localidade"]["id"])
        val_str = str(item["serie"]["2022"]).strip()
        pop_map[gid] = int(val_str) if val_str.isdigit() else 0
    return pop_map


def verify_manifest_hashes(root: pathlib.Path) -> tuple[bool, int]:
    manifest_json = root / "data" / "manifest_hashes.json"
    meta = json.loads(manifest_json.read_text(encoding="utf-8"))
    files = meta["files"]
    for rel_path, info in files.items():
        actual = hashlib.sha256((root / rel_path).read_bytes()).hexdigest()
        if actual != info["sha256"]:
            return False, len(files)
    return True, len(files)
# [/IA]


# [IA] Google Gemini (Carbon), OpenAI Codex (GPT-6.2 Sol) e Astra – 2026-11-18/19 e 2026-12-07 – Auditoria dos 78 municípios (incl. versoes_modelo), conciliação offline Canais 2/3 e gráficos E1
def carregar_snapshot(root: pathlib.Path, nome: str) -> dict[str, Any]:
    path = root / "data" / nome
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def comparar_com_portal(
    prefixo: str, api: pd.Series | None, relatorio: dict[str, Any]
) -> dict[str, Any]:
    linha_portal = relatorio.get("linha_tabela", {})
    cor = linha_portal.get("nivel", "").casefold()
    nivel_portal = PORTAL_LEVELS.get(cor)
    casos_portal = linha_portal.get("casos notif.")
    nivel_api = int(api["nivel"]) if api is not None else None
    casos_api = int(api["casos"]) if api is not None and pd.notna(api["casos"]) else None
    versao_api = str(api["versao_modelo"]) if api is not None else None
    concorda = None
    if nivel_api is not None and nivel_portal is not None:
        concorda = nivel_api == nivel_portal
    return {
        f"{prefixo}_nivel_api": nivel_api,
        f"{prefixo}_nivel_portal": nivel_portal,
        f"{prefixo}_concorda": concorda,
        f"{prefixo}_status": {None: "sem comparação", True: "concorda", False: "diverge"}[concorda],
        f"{prefixo}_casos_api": casos_api,
        f"{prefixo}_casos_portal": int(casos_portal) if casos_portal not in (None, "", "nan") else None,
        f"{prefixo}_versao_modelo": versao_api,
        f"{prefixo}_url_portal": relatorio.get("url"),
        f"{prefixo}_consulta_portal": relatorio.get("consulta_em"),
    }


def run(root: pathlib.Path = ROOT) -> dict[str, Any]:
    plot_utils.setup_bw_style()
    raw_dir = root / "data" / "raw"
    res_dir = root / "results"
    tab_dir = res_dir / "tabelas"
    fig_dir = res_dir / "figuras"
    tab_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    hashes_ok, n_hashed_files = verify_manifest_hashes(root)
    assert hashes_ok, "Falha de integridade: hash SHA-256 divergente do manifesto!"

    municipios = json.loads((raw_dir / "ibge_municipios_es.json").read_text(encoding="utf-8"))
    municipios_sorted = sorted(municipios, key=lambda m: int(m["id"]))
    pop_map = load_censo2022_pop(raw_dir)

    audit_rows: list[dict[str, Any]] = []
    years = list(range(2015, 2026))
    es_casos_por_ano = dict.fromkeys(years, 0)
    es_casprov_por_ano = dict.fromkeys(years, 0)
    heatmap_matrix = np.zeros((len(municipios_sorted), len(years)), dtype=np.float64)
    mun_labels: list[str] = []

    serra_audit: markov.SeriesAudit | None = None
    chosen_audit: markov.SeriesAudit | None = None
    first_try_info: dict[str, Any] = {}

    for idx, mun in enumerate(municipios_sorted):
        gid = str(mun["id"])
        nome = mun["nome"]
        df_raw = pd.read_csv(raw_dir / f"{gid}.csv")
        aud = markov.prepare_and_audit_series(df_raw, 2015, 2025)
        for ano, registros_ano in df_raw.groupby(df_raw["SE"] // 100):
            if ano in es_casos_por_ano:
                es_casos_por_ano[ano] += int(registros_ano["casos"].sum())
                if "casprov" in registros_ano:
                    es_casprov_por_ano[ano] += int(registros_ano["casprov"].sum())

        # Verificação obrigatória E1: soma por nível == semanas com nível válido
        sum_levels = sum(aud.level_counts.values())
        assert sum_levels == aud.weeks_with_valid_level, f"Soma de níveis inconsistente em {gid}"

        eligible = (aud.valid_transitions >= 400) and all(aud.level_counts[s] >= 5 for s in markov.STATES)

        audit_rows.append(
            {
                "geocode": gid,
                "municipio": nome,
                "pop_censo2022": pop_map.get(gid, 0),
                "semanas_esperadas": aud.expected_weeks,
                "semanas_observadas": aud.unique_observed_weeks,
                "semanas_com_nivel": aud.weeks_with_valid_level,
                "lacunas": aud.missing_weeks,
                "duplicatas": aud.duplicate_rows,
                "transicoes_validas": aud.valid_transitions,
                "n_nivel_1": aud.level_counts[1],
                "n_nivel_2": aud.level_counts[2],
                "n_nivel_3": aud.level_counts[3],
                "n_nivel_4": aud.level_counts[4],
                "elegivel": eligible,
                "n_versoes_modelo": len(aud.model_versions),
                "versoes_modelo": json.dumps(aud.model_versions, ensure_ascii=False),
                "versao_min": aud.model_versions[0] if aud.model_versions else "",
                "versao_max": aud.model_versions[-1] if aud.model_versions else "",
            }
        )

        # Fração anual de semanas em nível >= 3 para o mapa de calor
        df_c = aud.cleaned_df.copy()
        df_c["ano"] = df_c["SE"] // 100
        for y_i, y in enumerate(years):
            sub = df_c[df_c["ano"] == y]
            if len(sub) > 0:
                heatmap_matrix[idx, y_i] = float((sub["nivel"] >= 3).mean())
        mun_labels.append(nome)

        if gid == SERRA_CODE:
            serra_audit = aud
        if gid == CHOSEN_CODE:
            chosen_audit = aud
        if gid == FIRST_TRY_CODE:
            first_try_info = {
                "geocode": gid,
                "municipio": nome,
                "elegivel": eligible,
                "transicoes_validas": aud.valid_transitions,
                "level_counts": aud.level_counts,
            }

    assert serra_audit is not None and chosen_audit is not None

    df_aud = pd.DataFrame(audit_rows)
    df_aud.to_csv(res_dir / "e1_auditoria.csv", index=False)
    df_aud.to_csv(tab_dir / "e1_auditoria.csv", index=False)

    # Conferência Canal 2: 10 semanas sorteadas com numpy.random.default_rng(2026)
    df_serra_clean = serra_audit.cleaned_df.sort_values("SE").reset_index(drop=True)
    df_chosen_clean = chosen_audit.cleaned_df.sort_values("SE").reset_index(drop=True)
    rng = np.random.default_rng(2026)
    sampled_idx = np.sort(rng.choice(len(df_serra_clean), size=10, replace=False))

    portal_snap = carregar_snapshot(root, "canal2_portal_snapshot.json").get("relatorios", {})
    portal_por_semana = {
        codigo: {linha["SE"]: linha for linha in portal_snap.get(codigo, [])}
        for codigo in (SERRA_CODE, CHOSEN_CODE)
    }
    cachoeiro_por_semana = df_chosen_clean.set_index("SE")

    c2_rows: list[dict[str, Any]] = []
    for i_row in sampled_idx:
        rs = df_serra_clean.iloc[i_row]
        se_val = int(rs["SE"])
        d_str = str(rs["data_iniSE"])[:10]
        rc = cachoeiro_por_semana.loc[se_val] if se_val in cachoeiro_por_semana.index else None

        c2_rows.append(
            {
                "SE": se_val,
                "data_iniSE": d_str,
                **comparar_com_portal("serra", rs, portal_por_semana[SERRA_CODE].get(se_val, {})),
                **comparar_com_portal("cachoeiro", rc, portal_por_semana[CHOSEN_CODE].get(se_val, {})),
            }
        )
    df_c2 = pd.DataFrame(c2_rows).convert_dtypes()
    df_c2.to_csv(tab_dir / "e1_conferencia_canal2.csv", index=False)
    comparacoes_c2 = {
        local: int(df_c2[f"{local}_concorda"].notna().sum())
        for local in ("serra", "cachoeiro")
    }

    # Canal 3: totais impressos nas fontes de vigilância, preservando a definição de cada medida.
    sesa_snap = carregar_snapshot(root, "canal3_sesa_snapshot.json")
    anuais: dict[int, dict[str, Any]] = {}
    for y in years:
        serra_y = df_serra_clean[df_serra_clean["SE"] // 100 == y]
        serra_casos_api = int(serra_y["casos"].sum())
        fontes_serra = sesa_snap.get("serra", {}).get(str(y), {})
        sesa = fontes_serra.get("sesa", {})
        rag = fontes_serra.get("rag", {})
        sesa_estado = sesa_snap.get("estado", {}).get(str(y), {})
        notificados_sesa = sesa.get("notificados")
        diferenca = serra_casos_api - notificados_sesa if notificados_sesa is not None else None
        if sesa.get("confirmados_laboratorial") is not None:
            confirmados_sesa = sesa["confirmados_laboratorial"] + sesa["confirmados_clinico_epidemiologico"]
        else:
            confirmados_sesa = None
        anuais[y] = {
            "ano": y,
            "serra_casos_api": serra_casos_api,
            "serra_casprov_api": int(serra_y["casprov"].sum()) if "casprov" in serra_y else None,
            "es_casos_api": es_casos_por_ano[y],
            "es_casprov_api": es_casprov_por_ano[y],
            "serra_notificados_sesa": notificados_sesa,
            "serra_diferenca_notificados_api_menos_sesa": diferenca,
            "serra_diferenca_percentual_sobre_sesa": 100 * diferenca / notificados_sesa if notificados_sesa else None,
            "serra_confirmados_sesa_soma": confirmados_sesa,
            "serra_descartados_sesa": sesa.get("descartados"),
            "serra_em_investigacao_sesa": sesa.get("em_investigacao"),
            "serra_indefinidos_sesa": sesa.get("em_branco_ignorado_inconsistencia"),
            "serra_fonte_sesa_url": sesa.get("url"),
            "serra_fonte_sesa_localizador": sesa.get("localizador"),
            "serra_fonte_sesa_publicacao": sesa.get("publicado_em"),
            "serra_fonte_sesa_extracao": sesa.get("extracao_esus_vs_em"),
            "serra_fonte_sesa_nota": sesa.get("nota"),
            "serra_provaveis_rag": rag.get("provaveis"),
            "serra_confirmados_rag": rag.get("confirmados"),
            "serra_fonte_rag_url": rag.get("url"),
            "serra_fonte_rag_localizador": rag.get("localizador"),
            "es_provaveis_sesa": sesa_estado.get("provaveis"),
            "es_confirmados_sesa": sesa_estado.get("confirmados"),
            "es_fonte_sesa_url": sesa_estado.get("url"),
            "fontes_consulta_em": sesa_snap.get("consulta_em") if fontes_serra or sesa_estado else None,
        }
    pd.DataFrame(anuais.values()).convert_dtypes().to_csv(
        tab_dir / "e1_conferencia_canal3_anual.csv", index=False
    )

    # Figura 1 (E1): Série temporal semanal de níveis de alerta de Serra (2015–2025)
    fig1, (ax1a, ax1b) = plt.subplots(
        2, 1, figsize=(10.0, 5.2), sharex=True, gridspec_kw={"height_ratios": [1.25, 1.0]}
    )
    dates_serra = pd.to_datetime(df_serra_clean["data_iniSE"])
    levels_serra = df_serra_clean["nivel"].to_numpy()
    casos_serra = df_serra_clean["casos"].to_numpy()

    # Sombreado alternado por ano para facilitar leitura P&B
    for y in range(2015, 2026, 2):
        ax1a.axvspan(pd.Timestamp(f"{y}-01-01"), pd.Timestamp(f"{y}-12-31"), color="#f0f0f0", zorder=0)
        ax1b.axvspan(pd.Timestamp(f"{y}-01-01"), pd.Timestamp(f"{y}-12-31"), color="#f0f0f0", zorder=0)

    ax1a.step(dates_serra, levels_serra, where="post", color="#111111", linewidth=1.15, zorder=3)
    high_mask = levels_serra == 4
    ax1a.scatter(
        dates_serra[high_mask],
        levels_serra[high_mask],
        color="#000000",
        marker="s",
        s=11,
        label="Nível 4 (Vermelho / Epidemia)",
        zorder=4,
    )
    ax1a.set_yticks([1, 2, 3, 4])
    ax1a.set_yticklabels(["1 (Verde)", "2 (Amarelo)", "3 (Laranja)", "4 (Vermelho)"])
    ax1a.set_ylim(0.7, 4.35)
    ax1a.set_ylabel("Nível de alerta")
    ax1a.set_title("(a) Sequência semanal dos níveis de alerta do InfoDengue — Serra (ES), 2015–2025")
    ax1a.grid(True, axis="y")
    ax1a.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#888888")

    ax1b.fill_between(dates_serra, 0, casos_serra, color="#7a7a7a", alpha=0.55, step="post")
    ax1b.plot(dates_serra, casos_serra, color="#1a1a1a", linewidth=0.8)
    ax1b.set_ylabel("Casos notificados / SE")
    ax1b.set_xlabel("Ano epidemiológico")
    ax1b.set_title("(b) Volume semanal de notificações brutas registradas na API — Serra (ES)")
    ax1b.grid(True)

    fig1.tight_layout()
    plot_utils.save_figure(fig1, fig_dir, "fig_e1_serra_serie")

    # Figura 2 (E1): Mapa de calor município x ano (fração de semanas em nível >= 3, escala de cinza)
    mean_frac = heatmap_matrix.mean(axis=1)
    order_mun = np.argsort(-mean_frac)
    mat_ordered = heatmap_matrix[order_mun, :]
    labels_ordered = [mun_labels[i] for i in order_mun]

    fig2, ax2 = plt.subplots(figsize=(8.6, 11.2))
    im = ax2.imshow(mat_ordered, aspect="auto", cmap="Greys", vmin=0.0, vmax=max(0.65, float(mat_ordered.max())))
    ax2.set_xticks(range(len(years)))
    ax2.set_xticklabels([str(y) for y in years])
    ax2.set_yticks(range(len(labels_ordered)))
    # Destaca Serra e Cachoeiro no rótulo
    formatted_labels = []
    for nm in labels_ordered:
        if nm in ("Serra", "Cachoeiro de Itapemirim"):
            formatted_labels.append(f"► {nm.upper()}")
        else:
            formatted_labels.append(nm)
    ax2.set_yticklabels(formatted_labels, fontsize=6.4)
    ax2.set_xlabel("Ano epidemiológico")
    ax2.set_ylabel("Municípios do Espírito Santo (ordenados pela média 2015–2025)")
    ax2.set_title("Fração anual de semanas epidemiológicas em alerta laranja ou vermelho (nível ≥ 3)")
    cbar = fig2.colorbar(im, ax=ax2, fraction=0.03, pad=0.02)
    cbar.set_label("Proporção de semanas com nível ≥ 3")
    fig2.tight_layout()
    plot_utils.save_figure(fig2, fig_dir, "fig_e1_heatmap_es")

    n_elig = int(df_aud["elegivel"].sum())
    chosen_row = df_aud[df_aud["geocode"] == CHOSEN_CODE].iloc[0].to_dict()
    serra_row = df_aud[df_aud["geocode"] == SERRA_CODE].iloc[0].to_dict()

    return {
        "all_checks_passed": bool(
            hashes_ok
            and len(df_aud) == 78
            and int(df_aud["lacunas"].sum()) == 0
            and bool(chosen_row["elegivel"])
            and comparacoes_c2["serra"] == len(sampled_idx)
            and comparacoes_c2["cachoeiro"] == len(sampled_idx)
            and anuais[2023]["serra_notificados_sesa"] is not None
        ),
        "n_municipios": len(df_aud),
        "n_hashed_files": n_hashed_files,
        "n_elegiveis": n_elig,
        "n_inelegiveis": 78 - n_elig,
        "total_lacunas_es": int(df_aud["lacunas"].sum()),
        "total_duplicatas_es": int(df_aud["duplicatas"].sum()),
        "total_transicoes_es": int(df_aud["transicoes_validas"].sum()),
        "serra": serra_row,
        "chosen": chosen_row,
        "first_try_discarded": first_try_info,
        "canal2_concordancia_serra": f"{int(df_c2['serra_concorda'].sum())}/{comparacoes_c2['serra']}",
        "canal2_concordancia_cachoeiro": f"{int(df_c2['cachoeiro_concorda'].sum())}/{comparacoes_c2['cachoeiro']}",
        "canal2_comparacoes": comparacoes_c2,
        "canal2_semanas_sorteadas_por_municipio": len(sampled_idx),
        "canal3_serra_2023": anuais[2023],
        "canal3_serra_2024": anuais[2024],
        "es_2023_casos_api": anuais[2023]["es_casos_api"],
        "es_2024_casos_api": anuais[2024]["es_casos_api"],
        "serra_2024_casos_api": anuais[2024]["serra_casos_api"],
        "serra_2024_casprov_api": anuais[2024]["serra_casprov_api"],
    }
# [/IA]


if __name__ == "__main__":
    out = run()
    print(json.dumps(out, indent=2, ensure_ascii=False))

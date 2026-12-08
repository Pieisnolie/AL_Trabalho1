"""
Aquisição e congelamento dos dados públicos (Seção 5 do edital).

Executa o download único:
1. Lista oficial dos 78 municípios do Espírito Santo via API de Localidades do IBGE.
2. População residente do Censo Demográfico 2022 via API de Agregados do IBGE (Tabela 4714).
3. Séries semanais completas (2015–2025, SE 1–53) de dengue para os 78 municípios via API InfoDengue.
4. Registro integral em data/MANIFEST.txt (timestamp, URL, linhas e SHA-256) sem edição manual dos CSVs.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import pathlib
import sys
import time
from typing import Any

import requests

ROOT = pathlib.Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
MANIFEST_TXT = ROOT / "data" / "MANIFEST.txt"
MANIFEST_JSON = ROOT / "data" / "manifest_hashes.json"

IBGE_MUN_URL = "https://servicodados.ibge.gov.br/api/v1/localidades/estados/32/municipios"
IBGE_POP_URL = (
    "https://servicodados.ibge.gov.br/api/v3/agregados/4714/periodos/2022/"
    "variaveis/93?localidades=N6[N3[32]]"
)
INFODENGUE_URL = (
    "https://info.dengue.mat.br/api/alertcity?geocode={g}&disease=dengue"
    "&format=csv&ew_start=1&ew_end=53&ey_start={a}&ey_end={b}"
)


# [IA] Google Gemini (Carbon) – 2026-11-18 – Download resiliente com registro SHA-256 e manifesto auditável
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def count_csv_rows(data: bytes) -> int:
    text = data.decode("utf-8", errors="replace").strip()
    if not text:
        return 0
    lines = text.splitlines()
    return max(0, len(lines) - 1)


def fetch_with_retry(session: requests.Session, url: str, retries: int = 4, timeout: int = 45) -> bytes:
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            resp = session.get(url, timeout=timeout)
            resp.raise_for_status()
            return resp.content
        except Exception as exc:
            last_err = exc
            wait = 1.5 * attempt
            print(f"  [aviso] tentativa {attempt}/{retries} falhou para {url}: {exc}. Aguardando {wait:.1f}s...")
            time.sleep(wait)
    raise RuntimeError(f"Falha definitiva ao baixar {url}") from last_err


def download_municipality_csv(session: requests.Session, geocode: str, y_start: int = 2015, y_end: int = 2025) -> tuple[bytes, str]:
    url = INFODENGUE_URL.format(g=geocode, a=y_start, b=y_end)
    content = fetch_with_retry(session, url)
    n_rows = count_csv_rows(content)
    # Se porventura a resposta vier truncada (< 500 semanas para 11 anos), consulta ano a ano e concatena
    if n_rows < 500:
        header_line: str | None = None
        body_lines: list[str] = []
        for year in range(y_start, y_end + 1):
            y_url = INFODENGUE_URL.format(g=geocode, a=year, b=year)
            y_bytes = fetch_with_retry(session, y_url)
            lines = y_bytes.decode("utf-8", errors="replace").splitlines()
            if not lines:
                continue
            if header_line is None:
                header_line = lines[0]
            body_lines.extend(lines[1:])
            time.sleep(0.4)
        merged = ("\n".join([header_line or ""] + body_lines) + "\n").encode("utf-8")
        return merged, f"{url} (fallback anual concatenado)"
    return content, url


def main(force: bool = False) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": "IFES-CampusSerra-AlgebraLinear-TemaA/2026.2"})

    manifest_entries: dict[str, dict[str, Any]] = {}
    started_at = dt.datetime.now(dt.timezone.utc).astimezone().isoformat(timespec="seconds")
    print(f"[download] Iniciando aquisição oficial em {started_at}")

    # 1. Lista de municípios do ES (IBGE)
    mun_path = RAW_DIR / "ibge_municipios_es.json"
    if force or not mun_path.exists():
        mun_bytes = fetch_with_retry(session, IBGE_MUN_URL)
        mun_path.write_bytes(mun_bytes)
    else:
        mun_bytes = mun_path.read_bytes()

    municipios = json.loads(mun_bytes.decode("utf-8"))
    municipios_sorted = sorted(municipios, key=lambda m: int(m["id"]))
    assert len(municipios_sorted) == 78, f"Esperados 78 municípios no ES, obtidos {len(municipios_sorted)}"
    manifest_entries["data/raw/ibge_municipios_es.json"] = {
        "timestamp": dt.datetime.now(dt.timezone.utc).astimezone().isoformat(timespec="seconds"),
        "url": IBGE_MUN_URL,
        "lines": len(mun_bytes.splitlines()),
        "data_rows": len(municipios_sorted),
        "bytes": len(mun_bytes),
        "sha256": sha256_bytes(mun_bytes),
    }

    # 2. Censo 2022 população residente (IBGE Sidra/Agregados 4714)
    pop_path = RAW_DIR / "ibge_censo2022_pop_es.json"
    if force or not pop_path.exists():
        pop_bytes = fetch_with_retry(session, IBGE_POP_URL)
        pop_path.write_bytes(pop_bytes)
    else:
        pop_bytes = pop_path.read_bytes()

    manifest_entries["data/raw/ibge_censo2022_pop_es.json"] = {
        "timestamp": dt.datetime.now(dt.timezone.utc).astimezone().isoformat(timespec="seconds"),
        "url": IBGE_POP_URL,
        "lines": len(pop_bytes.splitlines()),
        "data_rows": 78,
        "bytes": len(pop_bytes),
        "sha256": sha256_bytes(pop_bytes),
    }

    # 3. Séries semanais InfoDengue (78 municípios, 2015–2025)
    for idx, mun in enumerate(municipios_sorted, start=1):
        geocode = str(mun["id"])
        nome = mun["nome"]
        csv_path = RAW_DIR / f"{geocode}.csv"
        rel_key = f"data/raw/{geocode}.csv"
        if not force and csv_path.exists() and csv_path.stat().st_size > 1000:
            raw_bytes = csv_path.read_bytes()
            used_url = INFODENGUE_URL.format(g=geocode, a=2015, b=2025)
            ts = dt.datetime.fromtimestamp(csv_path.stat().st_mtime).astimezone().isoformat(timespec="seconds")
            print(f"  [{idx:02d}/78] {geocode} ({nome}): já congelado ({count_csv_rows(raw_bytes)} semanas)")
        else:
            t_req = time.time()
            raw_bytes, used_url = download_municipality_csv(session, geocode, 2015, 2025)
            csv_path.write_bytes(raw_bytes)
            ts = dt.datetime.now(dt.timezone.utc).astimezone().isoformat(timespec="seconds")
            rows = count_csv_rows(raw_bytes)
            elapsed = time.time() - t_req
            print(f"  [{idx:02d}/78] {geocode} ({nome}): {rows} semanas baixadas em {elapsed:.2f}s")
            # Pausa respeitosa entre requisições conforme Seção 5 do edital
            if idx < len(municipios_sorted):
                time.sleep(0.55)

        manifest_entries[rel_key] = {
            "geocode": geocode,
            "municipio": nome,
            "timestamp": ts,
            "url": used_url,
            "lines": len(raw_bytes.splitlines()),
            "data_rows": count_csv_rows(raw_bytes),
            "bytes": len(raw_bytes),
            "sha256": sha256_bytes(raw_bytes),
        }

    finished_at = dt.datetime.now(dt.timezone.utc).astimezone().isoformat(timespec="seconds")

    # Escrita do MANIFEST.txt legível e auditável
    lines_out = [
        "# MANIFESTO DE CONGELAMENTO DE DADOS BRUTOS — TEMA A (ÁLGEBRA LINEAR 2026/2)",
        "# Instituição: Instituto Federal do Espírito Santo (IFES) – Campus Serra",
        f"# Início da coleta : {started_at}",
        f"# Término da coleta: {finished_at}",
        f"# Total de arquivos: {len(manifest_entries)} (2 metadados IBGE + 78 séries municipais InfoDengue)",
        "# Regra: Arquivos em data/raw/ preservados sem edição manual; verificados por SHA-256 em run_all.py.",
        "#",
        "# ARQUIVO | DATA_HORA | LINHAS_TOTAIS | REGISTROS | BYTES | SHA256 | URL",
    ]
    for rel_path, meta in manifest_entries.items():
        lines_out.append(
            f"{rel_path} | {meta['timestamp']} | {meta['lines']} | {meta['data_rows']} | "
            f"{meta['bytes']} | {meta['sha256']} | {meta['url']}"
        )

    MANIFEST_TXT.write_text("\n".join(lines_out) + "\n", encoding="utf-8")
    MANIFEST_JSON.write_text(
        json.dumps(
            {
                "started_at": started_at,
                "finished_at": finished_at,
                "total_files": len(manifest_entries),
                "files": manifest_entries,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"[download] Concluído! Manifesto gravado em {MANIFEST_TXT}")
# [/IA]


if __name__ == "__main__":
    force_flag = "--force" in sys.argv
    main(force=force_flag)

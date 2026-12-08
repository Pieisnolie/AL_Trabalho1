"""
Pipeline reprodutível offline (Seção 4 e Seção 11 do edital).

Regenera integralmente, a partir exclusivamente da cópia congelada em data/raw/
(bloqueando conexões externas de rede para garantir execução 100% offline),
todas as auditorias, matrizes, verificações independentes, tabelas CSV e figuras de alta resolução
das Etapas 1 a 8 do Tema A.
"""

from __future__ import annotations

import json
import pathlib
import socket
import sys
import time
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import etapa1, etapa2, etapa3, etapa4, etapa5, etapa6, etapa7, etapa8  # noqa: E402


# [IA] Google Gemini (Carbon) – 2026-11-18 – Orquestração offline com bloqueio de rede e auditoria consolidada
def _disable_network() -> None:
    """Garante estruturalmente que run_all.py não realiza nenhuma chamada de rede."""

    def _blocked_connect(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("Acesso à internet bloqueado em run_all.py: use apenas data/raw/ congelado!")

    socket.socket.connect = _blocked_connect  # type: ignore[method-assign]


def run_pipeline() -> dict[str, Any]:
    _disable_network()
    t0 = time.time()
    print("=" * 74)
    print("EXECUÇÃO OFFLINE REPRODUTÍVEL — TEMA A (VIGILÂNCIA EM ESTADOS / DENGUE ES)")
    print("=" * 74)

    stages = [
        ("etapa1", "Etapa 1 — Auditoria dos 78 municípios, Canais 2/3 e mapas", etapa1.run),
        ("etapa2", "Etapa 2 — Matrizes C, P_hat, erros-padrão e Laplace", etapa2.run),
        ("etapa3", "Etapa 3 — Distribuição estacionária (3 métodos) e primitividade", etapa3.run),
        ("etapa4", "Etapa 4 — Espectro, meia-vida, P^52 e condicionamento", etapa4.run),
        ("etapa5", "Etapa 5 — Permanência, corridas não censuradas, M e Kac", etapa5.run),
        ("etapa6", "Etapa 6 — Cadeias absorventes, B, episódios IC 95% e Neumann", etapa6.run),
        ("etapa7", "Etapa 7 — Previsão fora da amostra (2023–2025) Brier/Log", etapa7.run),
        ("etapa8", "Etapa 8 — Sazonalidade G^2, 2ª ordem (16 estados) e municípios", etapa8.run),
    ]

    summary_all: dict[str, Any] = {}
    for key, label, fn in stages:
        ts = time.time()
        print(f"-> Executando {label} ...")
        out = fn(ROOT)
        dt_s = time.time() - ts
        ok = bool(out.get("all_checks_passed", False))
        status_str = "OK" if ok else "FALHA"
        print(f"   [{status_str}] concluída em {dt_s:.2f}s")
        if not ok:
            raise RuntimeError(f"Verificação obrigatória falhou em {key}!")
        summary_all[key] = out

    total_elapsed = time.time() - t0
    summary_all["_meta"] = {
        "total_runtime_seconds": round(total_elapsed, 3),
        "all_stages_verified": True,
    }

    res_json = ROOT / "results" / "resumo_etapas.json"
    res_json.write_text(json.dumps(summary_all, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=" * 74)
    print(f"PIPELINE CONCLUÍDO EM {total_elapsed:.2f}s — Resumo salvo em {res_json}")
    print("RUN_ALL_VERIFIED_OK")
    return summary_all


def verify_existing() -> None:
    res_json = ROOT / "results" / "resumo_etapas.json"
    if not res_json.exists():
        run_pipeline()
        return
    data = json.loads(res_json.read_text(encoding="utf-8"))
    for k in [f"etapa{i}" for i in range(1, 9)]:
        assert data[k]["all_checks_passed"] is True, f"{k} não verificada!"
    ok_hash, _ = etapa1.verify_manifest_hashes(ROOT)
    assert ok_hash, "Manifesto SHA-256 inválido!"
    print("RUN_ALL_VERIFIED_OK")
# [/IA]


if __name__ == "__main__":
    if "--verify-only" in sys.argv:
        verify_existing()
    else:
        run_pipeline()

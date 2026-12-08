"""Compila localmente o relatório com Tectonic ou latexmk."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory


# [IA] OpenAI Codex (GPT-6.2 Sol) – 2026-11-19 – Compilação local da fonte LaTeX na classe Ifes8
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", help="Caminho de tectonic ou latexmk.")
    args = parser.parse_args()
    engine = args.engine or os.environ.get("TEX_ENGINE") or shutil.which("tectonic") or shutil.which("latexmk")
    if not engine:
        parser.exit(2, "Tectonic ou latexmk não encontrado. Use --engine com o caminho do executável.\n")

    report = Path(__file__).resolve().parent
    target = report / "AL-2026-2-TemaA-20212bsi0197-20222bsi0180.pdf"
    named_engine = shutil.which(engine)
    engine_path = Path(named_engine or engine).resolve()
    with TemporaryDirectory(prefix="al-temaa-tex-") as workspace:
        if "latexmk" in engine_path.stem.lower():
            options = ["-xelatex", "-interaction=nonstopmode", "-halt-on-error", f"-outdir={workspace}"]
        else:
            options = ["--keep-logs", "--outdir", workspace]
        subprocess.run([str(engine_path), *options, "main.tex"], cwd=report, check=True)
        shutil.copyfile(Path(workspace) / "main.pdf", target)
    print(target)
# [/IA]


if __name__ == "__main__":
    main()

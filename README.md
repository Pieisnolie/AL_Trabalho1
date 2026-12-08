# Vigilância em estados

Cadeias de Markov e a dinâmica dos alertas de dengue no Espírito Santo. Trabalho prático de Álgebra Linear, Tema A, IFES Campus Serra, 2026/2. Professor Fidelis Zanetti de Castro.

## Integrantes

- Bernardo Simão Rosa (20212bsi0197)
- Dominic Michael Cassidy (20222bsi0180)

## Arquivos para abrir

- **Relatório** `relatorio/AL-2026-2-TemaA-20212bsi0197-20222bsi0180.pdf` (gerado por `python relatorio/gerar_relatorio.py`). Contém cinco demonstrações, resultados de E1 a E8, discussão, referências e apêndices.
- **Registro de IA** `IA_REGISTRO.md`. Reúne os prompts relevantes, datas, ferramentas e conferências realizadas (Seção 10); o Apêndice A do relatório traz a tabela consolidada, a marcação por seção/página e o termo de responsabilidade assinado.
- **Dados e conferências** `data/raw/`, `data/MANIFEST.txt`, `data/manifest_hashes.json`, `data/canal2_portal_snapshot.json` e `data/canal3_sesa_snapshot.json`.
- **Resultados** `results/resumo_etapas.json`, `results/e1_auditoria.csv`, `results/tabelas/` e `results/figuras/`.

A análise usa os quatro níveis de alerta semanais do InfoDengue de 2015 a 2025. Serra é o município comum. Cachoeiro de Itapemirim foi selecionado por seu contraste regional e por atender aos critérios, com 573 transições válidas e pelo menos cinco semanas em cada nível. Domingos Martins foi avaliado e descartado por ter duas semanas no nível 3. O agregado estadual soma as matrizes de contagens municipais.

## Reproduzir

Ambiente conferido com Python 3.13.5. Os cálculos usam as dependências fixadas em `requirements.txt`.

```powershell
python -m pip install -r requirements.txt
python -m pytest -q
python run_all.py
```

O pipeline usa as séries congeladas e os extratos locais dos Canais 2 e 3. Leva cerca de 25 segundos neste computador. As discrepâncias entre fontes são informadas no resultado da Etapa 1. Os 80 hashes dos arquivos brutos podem ser conferidos nos manifestos. `src/download.py` documenta a aquisição inicial. Baixar os dados de novo pode alterar a versão histórica consultada.

Para compilar o PDF, use Tectonic 0.17 ou latexmk com XeLaTeX, BibTeX e os pacotes da classe Ifes8/abnTeX2. A classe `relatorio/ifes8.cls` foi obtida da distribuição pública do autor, revisão `fedf581370fb104f11a6acf35128b75d7ffae438`. Sua licença acompanha o arquivo.

```powershell
python relatorio/gerar_relatorio.py
```

Se o compilador estiver fora do PATH, use `--engine` com o caminho do executável. Uma instalação nova de Tectonic pode precisar baixar os pacotes LaTeX. O PDF é gravado em `relatorio/AL-2026-2-TemaA-20212bsi0197-20222bsi0180.pdf`.

## Origem das tabelas e figuras

| Etapa | Gerador | Artefatos em results |
| --- | --- | --- |
| E1 | `src/etapa1.py` | `e1_auditoria.csv`, tabelas e1 de auditoria/Canal 2/Canal 3, série de Serra e mapa de calor |
| E2 | `src/etapa2.py` | `e2_matrizes_transicao.csv` e `fig_e2_matrizes_calor` |
| E3 | `src/etapa3.py` | `e3_distribuicao_estacionaria.csv` |
| E4 | `src/etapa4.py` | `e4_espectro_convergencia.csv` e `fig_e4_convergencia_espectral` |
| E5 | `src/etapa5.py` | `e5_permanencia_corridas.csv`, `e5_primeira_passagem.csv` e `fig_e5_duracao_nivel4` |
| E6 | `src/etapa6.py` | `e6_tempo_ate_vermelho.csv`, `e6_probabilidade_escalada.csv`, `e6_convergencia_neumann.csv` e `fig_e6_neumann_absorcao` |
| E7 | `src/etapa7.py` | `e7_avaliacao_previsoes.csv`, tabelas da série de 2024 e `fig_e7_previsao_2024` |
| E8 | `src/etapa8.py` | matrizes sazonais, cadeia de segunda ordem, municípios elegíveis, `e8_top10_pi4.csv`, `fig_e8_pi4_populacao` |
| Consolidado | `run_all.py` | `resumo_etapas.json` |
| Relatório | `relatorio/gerar_relatorio.py` | Compilação do texto, das tabelas e das figuras na classe Ifes8 |

As tabelas de síntese no texto remetem ao CSV ou à etapa pertinente do JSON. O PDF usa as figuras regeneradas em formato vetorial.

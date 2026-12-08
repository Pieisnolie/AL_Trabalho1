# Registro de uso de inteligência artificial

Registro do uso de ferramentas de inteligência artificial generativa como apoio ao desenvolvimento do trabalho **Tema A — Vigilância em estados: cadeias de Markov e a dinâmica dos alertas de dengue no Espírito Santo** (Álgebra Linear, IFES Campus Serra, 2026/2), conforme a Seção 10 do enunciado.

- **Integrantes:** Bernardo Simão Rosa (20212bsi0197) e Dominic Michael Cassidy (20222bsi0180)
- **Repositório:** `https://github.com/Pieisnolie/AL_Trabalho1`
- **Referência no relatório:** Apêndice A (tabela consolidada, seções/páginas e termo de responsabilidade assinado).
- **Marcação no código:** os blocos gerados ou sugeridos com apoio de IA estão delimitados entre `# [IA] ...` e `# [/IA]` nos arquivos `.py`.

---

## 1. Estruturação inicial e apoio na implementação (2026-11-18)

- **Ferramenta:** Google Gemini (Carbon)
- **Prompts relevantes:** pedidos para estruturar o projeto Python conforme o enunciado, automatizar a coleta congelada com hash SHA-256 e apoiar a implementação das rotinas matriciais de cadeias de Markov (Etapas 1–8) e testes iniciais contra a Tabela 1. 
- **Resumo das respostas obtidas:** forneceu rascunhos e blocos estruturais para `src/download.py`, `src/markov.py`, `src/plot_utils.py`, `src/etapa1.py`–`etapa8.py`, `run_all.py` e `tests/test_markov.py`, que foram revisados e ajustados pela dupla para execução offline.

---

## 2. Auditoria, verificações independentes e apoio na redação (2026-11-19)

- **Ferramenta:** OpenAI Codex (GPT-6.2 Sol)
- **Prompts relevantes:**
  - Auditoria do estado local e conferência dos entregáveis frente ao enunciado.
  - Pedidos para acrescentar verificações numéricas independentes nos módulos e testes, organizar a compilação local na classe `ifes8` e auxiliar na redação/formatação LaTeX dos capítulos e referências ABNT.
- **Resumo das respostas obtidas:** apontou ajustes necessários nas conferências externas (Canais 2 e 3), sugeriu checagens numéricas adicionais (polinômio característico, sobrevivência, potências, produto anual), gerou `relatorio/gerar_relatorio.py` e apoiou a estruturação/redação inicial em LaTeX, posteriormente revisada pela dupla com consulta às fontes originais e aos arquivos em `results/`.

---

## 3. Fluxo em dupla, depuração e revisão final (2026-12-01 a 2026-12-08)

- **Ferramentas:** Antigravity (assistente de desenvolvimento) e Astra (revisão local em 2026-12-07)
- **Prompts relevantes:**
  - Pedidos para organizar o repositório, corrigir a quebra de hashes SHA-256 no clone em Windows (`.gitattributes`), ajustar metadados/apêndices para os dois integrantes e revisar o texto para ficar direto e natural.
  - Checagem final contra as Seções 10, 11 e 12 do enunciado, fechamento do teste $\widehat{P}\mathbf{1}=\mathbf{1}$ e consolidação da declaração de IA.
- **Resumo das respostas obtidas:** auxiliou na depuração de ambiente/Git, na inclusão da coluna `versoes_modelo` na Etapa 1, em ajustes de legenda e referências cruzadas no LaTeX, na compilação via Tectonic e na organização final das marcações `# [IA]` e do Apêndice A.

---

Os integrantes revisaram e validaram em conjunto o código, os dados congelados, os testes automatizados (`pytest`), os resultados em `results/` e o relatório final, assumindo integral responsabilidade pelo trabalho entregue.

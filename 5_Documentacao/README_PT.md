# Trabalho de Grupo I: Análise Exploratória de Dados com PCA

**Onde se perde tempo nas caixas de um supermercado?**
Análise exploratória com PCA. Caso de estudo de suporte à potencial criação de um serviço de diagnóstico operacional a empresas de retalho por uma consultora (júnior) de logística.

- **Autor:** David Fernandes · nº 2022220497 (trabalho individual)
- **Curso:** Mestrado em Inteligência Artificial e Ciência de Dados
- **Unidade curricular:** Data Science for Quality Improvement (Estatística Industrial) · Prof. Marco S. Reis · DEQ, FCTUC
- **Data:** 29/10/2026

## Conteúdo da pasta

```
TG1_PCA_DavidFernandes_2022220497/
├── README.md                      apresentação do projeto (inglês)
├── 1_Apresentacao/
│   ├── TG1_PCA_DavidFernandes.pdf
│   └── TG1_PCA_DavidFernandes.pptx
├── 2_Codigo/
│   ├── analysis.py
│   ├── pos_data.py
│   ├── pca_utils.py
│   ├── requirements.txt
│   └── fonts/                     Rubik (Regular e SemiBold)
├── 3_Dados/
│   ├── originais/                 6 ficheiros CSV do dataset público
│   └── processados/               caixa_hora.csv e scores.csv
├── 4_Resultados/
│   ├── figuras/                   15 gráficos PNG (300 dpi)
│   └── tabelas/                   estatística descritiva, variância, loadings e resultados.json
└── 5_Documentacao/
    └── README_PT.md               este ficheiro
```

### 1_Apresentacao
**`TG1_PCA_DavidFernandes.pptx`**: os slides que servem de relatório (17 slides, incluindo um anexo), com notas do orador. Inclui motivação, caso de estudo, principais resultados, dados, aplicação da PCA (nº de componentes, loadings, scores, biplot), análise de observações anómalas (T² e Q), conclusões, contributo de IA e Ciência de Dados, referências e declaração de uso de IA.

### 2_Codigo
| Ficheiro | O que faz |
|---|---|
| `pos_data.py` | Lê os CSV originais e agrega as 163 269 transações por posto (ID do operador) e hora, calculando 10 indicadores operacionais: transações/hora, tempo médio e CV do tempo de transação, pausa entre clientes, ocupação, artigos por cesto, velocidade de leitura, valor por transação, % de pagamentos com cartão e carga da loja. |
| `pca_utils.py` | Funções de PCA: autoscaling, PCA por SVD, critério de Kaiser, análise paralela de Horn, T² de Hotelling com limite F, Q/SPE com limite de Jackson–Mudholkar, gráficos de contribuição e variância explicada por variável. |
| `analysis.py` | Pipeline completo: EDA (descritiva, histogramas, correlações), PCA com escolha do nº de componentes, loadings, scores, biplot, T² e Q, contribuições, perfil horário e teste de robustez sem outliers. Gera todas as figuras e tabelas. |
| `requirements.txt` | Bibliotecas Python necessárias. |
| `fonts/` | Fonte Rubik, usada nos gráficos (licença SIL Open Font). |

### 3_Dados
- **`originais/`**: o dataset tal como foi publicado, com dois ficheiros por período: as transações (`POS_transactions_*`) e os registos dos operadores (`POS_operator_logs_*`). São três períodos: dez. 2017, fev. 2019 e mar.–abr. 2019.
- **`processados/`**:
  - `caixa_hora.csv`: 6 267 observações (posto × hora) × 10 indicadores, mais as variáveis de contexto (tipo de caixa, período, dia, hora);
  - `scores.csv`: scores das 3 componentes principais de cada observação.

### 4_Resultados
- **`figuras/`**: os gráficos usados nos slides e alguns extra:
  - `01` histogramas;
  - `02` matriz de correlações;
  - `03` scree plot;
  - `04–05b` loadings;
  - `06–08` scores por tipo de caixa, período e hora;
  - `09` biplot;
  - `10` T² vs Q;
  - `11` contribuições;
  - `12` variância explicada por variável;
  - `13` perfil horário.
- **`tabelas/`**:
  - `tab_descritiva.csv`, `tab_variancia.csv` (valores próprios e % de variância) e `tab_loadings.csv`;
  - `resultados.json`, com todos os números citados nos slides.

## Como reproduzir

Requer Python 3.10 ou superior. A partir da pasta principal do repositório:

```bash
pip install -r 2_Codigo/requirements.txt
python 2_Codigo/analysis.py
```

Demora cerca de 10 segundos e volta a gerar `3_Dados/processados/` e `4_Resultados/` a partir dos dados originais.

## Principais decisões metodológicas
- **Unidade de análise:** um posto durante uma hora, com pelo menos 3 transações. O posto é identificado pelo ID do operador; nos self-checkout, cada ID corresponde a um terminal fixo.
- **Pausas entre clientes:** pausas acima de 10 minutos são tratadas como posto sem procura e ficam fora da mediana.
- **Pré-processamento:** autoscaling, porque os indicadores têm unidades diferentes.
- **Nº de componentes:** 3, que explicam 69,7% da variância. O critério de Kaiser e a análise paralela concordam.
- **Variáveis de contexto:** tipo de caixa, período, dia e hora ficam fora do modelo e servem só para interpretar os scores.
- **Observações anómalas:** limites de T² e Q a 95% e 99%; análise das 3 observações mais anómalas com gráficos de contribuição.

## Fonte dos dados
Antczak, T. & Weron, R. (2019). Point of Sale (POS) Data from a Supermarket: Transactions and Cashier Operations. *Data*, 4(2), 67. https://doi.org/10.3390/data4020067 (licença dos dados: CC BY-NC).

## Uso de IA
Este trabalho foi desenvolvido com o auxílio de IA (Claude, da Anthropic), que colaborou na pesquisa e seleção do conjunto de dados, na elaboração e depuração do código de análise e na redação dos slides. Todo o conteúdo gerado por IA foi revisto pelo autor.

# AIpp — Análise de Sentimentos e Filtração de Características sem LLM

Projeto desenvolvido pela **Diretoria de NLP-1 da TAIL (UFPB)** em 2023.1, com foco em **análise de sentimentos por sentença** e **extração/filtração estatística de características (aspectos)** em avaliações de aplicativos de *cloud gaming* — **sem uso de LLMs**.

---

## Proposta e Diferencial (NLP Clássico sem LLM)

Em vez de enviar milhares de avaliações para uma API de LLM, o **AIpp** utiliza um pipeline determinístico, leve e interpretável sobre **12.236 avaliações reais** (2014–2023) de 4 aplicativos:

- **GeForce NOW Cloud Gaming** (5.543 reviews)
- **PS Remote Play** (3.657 reviews)
- **Steam Link** (1.663 reviews)
- **Xbox Game Pass (Beta)** (1.373 reviews)

### Pipeline de Filtração de Características (`web/aspect_extractor.py`)

1. **Segmentação e polaridade por sentença (`data_games.ipynb`):** cada review é dividida em sentenças e classificada em positiva (`+1`), neutra (`0`) ou negativa (`-1`), permitindo que um mesmo comentário elogie um aspecto (ex.: *gráficos*) e critique outro (ex.: *fila de espera*).
2. **Agrupamento léxico de aspectos do domínio:** normaliza variações de termos em português em 19 aspectos objetivos (ex.: *Fila de espera*, *Latência / Lag*, *Gráficos / Imagem*, *Tela preta / Vídeo*, *Conta / Login*, *Preço / Assinatura*, *Acesso Gratuito*, *Bluetooth*, *Controle / Gamepad*, *Atualizações*, *Bugs / Estabilidade*).
3. **Pontuação discriminativa por Log-Odds Ratio suavizado vs. Baseline:** mede o quanto cada aspecto é proporcionalmente mais elogiado ou criticado em relação à taxa base de positividade do próprio aplicativo, ponderado por $\log(1 + \text{menções})$. Isso elimina o viés de frequência bruta onde palavras como *"servidor"* ou *"tela"* apareciam simultaneamente como elogio e reclamação.

---

## Funcionalidades do Dashboard (`web/AIpp.py`)

- **Visão geral por aplicativo:** proporção de frases positivas e nota média (1–5★) em gráficos *donut*.
- **Características Positivas vs. Negativas:** ranking discriminativo com `% de aprovação`, contagem de menções (`+ / -`) e gráfico interativo de barras divergentes em Altair.
- **Principais comentários:** frases mais curtidas separadas por polaridade (com sanitização segura via `ast.literal_eval` e `html.escape`).
- **Séries temporais interativas:** evolução anual da nota média e do volume de frases positivas vs. negativas.

---

## Como Executar Localmente

```bash
git clone https://github.com/talesnobre/AIpp.git
cd AIpp

python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows: .venv\Scripts\activate

pip install -r web/requirements.txt
streamlit run web/AIpp.py
```

---

## Estrutura do Repositório

```text
AIpp/
├── data_games.ipynb                  # Pipeline exploratório de segmentação e polaridade
├── web/
│   ├── AIpp.py                       # Aplicação principal em Streamlit
│   ├── aspect_extractor.py           # Extrator estatístico de aspectos (Log-Odds sem LLM)
│   ├── requirements.txt              # Dependências da aplicação web
│   ├── data/
│   │   ├── games.csv                 # Reviews originais + traduções
│   │   ├── games_sentiment.csv       # Reviews segmentadas e classificadas por sentença
│   │   └── app_tags.csv              # Tabela histórica de tags por frequência
│   ├── images/                       # Assets visuais do dashboard
│   └── pages/
│       ├── 2_Documentação.py         # Explicação do uso e da metodologia sem LLM
│       └── 3_Participantes.py        # Créditos da equipe TAIL-UFPB
├── LICENSE
└── README.md
```

---

## Licença

Distribuído sob a licença MIT. Consulte [`LICENSE`](./LICENSE) para mais detalhes.

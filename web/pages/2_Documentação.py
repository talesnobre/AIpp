from pathlib import Path
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent

st.set_page_config(
    page_title="Documentação — AIpp",
    page_icon="📖",
)

st.title("Documentação 📖")

st.markdown(
    """
    O **AIpp** é um dashboard interativo para **análise de sentimentos e filtração de características (aspectos)**
    em avaliações de aplicativos de *cloud gaming* — **100% baseado em NLP clássico e estatístico, sem uso de LLMs**.

    ### Como usar
    1. Na aba **AIpp**, selecione um dos 4 aplicativos disponíveis no menu suspenso (`Xbox Game Pass (Beta)`,
       `GeForce NOW Cloud Gaming`, `PS Remote Play` ou `Steam Link`).
    2. Explore a proporção de frases positivas, a nota média (1–5★), as características positivas/negativas
       filtradas automaticamente, os comentários mais curtidos e a evolução temporal.
    """
)

options_img = BASE_DIR / "images" / "options.png"
if options_img.exists():
    st.image(str(options_img), caption="Seleção de aplicativo no menu principal do AIpp")

st.markdown(
    """
    ### Como funciona a filtração de características sem LLM?

    Em abordagens simples baseadas apenas em **frequência bruta** (`Counter`), palavras muito comuns de um app
    (como *servidor*, *conta* ou *tela*) acabam aparecendo tanto nos elogios quanto nas reclamações.

    Para resolver isso sem depender de modelos generativos (LLMs), o módulo `aspect_extractor.py` aplica:
    1. **Mapeamento léxico de aspectos do domínio** (ex.: *Fila de espera*, *Latência / Lag*, *Gráficos / Imagem*,
       *Conta / Login*, *Preço / Assinatura*, *Tela preta / Vídeo*, *Bluetooth*, *Controle / Gamepad*, etc.).
    2. **Log-Odds Ratio suavizado em relação à taxa base de positividade do próprio app** (inspirado em
       *Monroe et al., 2008*), ponderado por $\\log(1 + \\text{menções})$.
    3. **Separação discriminativa:** um aspecto só entra em *Características Positivas* quando é elogiado
       **acima** da média de positividade daquele aplicativo, e em *Características Negativas* quando concentra
       reclamações acima do esperado.
    """
)

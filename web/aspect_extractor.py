"""Extração clássica de características/aspectos de reviews sem uso de LLMs.

Combina agrupamento léxico de aspectos do domínio (cloud gaming / remote play)
com Log-Odds Ratio suavizado em relação à taxa base de positividade de cada app
(inspirado em Monroe et al., 2008), evitando que termos frequentes apareçam ao
mesmo tempo como características positivas e negativas.
"""

from __future__ import annotations

import ast
import math
import re
from collections import Counter
from typing import Any

ASPECT_PATTERNS: dict[str, str] = {
    "Controle / Gamepad": r"\b(controle|controles|joystick|gamepad|dualsense|dualshock|manete)\b",
    "Bluetooth": r"\b(bluetooth)\b",
    "Conexão / Internet": r"\b(conex[aã]o|conectar|conecta|conectado|wi-?fi|internet|rede|5ghz|4g|5g|sinal)\b",
    "Servidores": r"\b(servidor|servidores|server|servers)\b",
    "Fila de espera": r"\b(fila|filas|espera|esperar|aguardar)\b",
    "Latência / Lag": r"\b(lag|lags|delay|atraso|lat[eê]ncia|ping|travamento|travando|trava|travar|engasg)\b",
    "Gráficos / Imagem": r"\b(gr[aá]fico|gr[aá]ficos|resolu[cç][aã]o|imagem|imagens|qualidade|fps|fluido|fluidez)\b",
    "Tela preta / Vídeo": r"\b(tela preta|tela|v[ií]deo|display)\b",
    "Áudio / Som": r"\b([aá]udio|audio|som|microfone|fone)\b",
    "Conta / Login": r"\b(conta|login|logar|senha|cadastro|cadastrar|sess[aã]o|vincular)\b",
    "Preço / Assinatura": r"\b(pre[cç]o|pagar|pago|assinatura|assinar|plano|planos|caro|dinheiro|cobran[cç]a|mensalidade|ultimate)\b",
    "Acesso Gratuito": r"\b(gr[aá]tis|gratuito|gratuita|gra[cç]a|free)\b",
    "Atualizações": r"\b(atualiza[cç][aã]o|atualiza[cç][oõ]es|atualizar|atualizei|update)\b",
    "Bugs / Estabilidade": r"\b(bug|bugs|erro|erros|falha|falhas|crash|fecha|fechando|glitch|problema|problemas)\b",
    "Controles na tela (Touch)": r"\b(touch|toque|bot[aã]o|bot[oõ]es|teclado|mouse)\b",
    "Configuração / Setup": r"\b(configura[cç][aã]o|configurar|parear|pareamento|emparelhar|c[oó]digo|compatibilidade|compat[ií]vel)\b",
    "Catálogo / Biblioteca": r"\b(cat[aá]logo|biblioteca|t[ií]tulos|variedade|lan[cç]amentos)\b",
    "Serviço / Experiência": r"\b(servi[cç]o|experi[eê]ncia|praticidade|portabilidade|mobilidade)\b",
    "Suporte / Atendimento": r"\b(suporte|atendimento|equipe|desenvolvedores)\b",
}

_COMPILED_PATTERNS: dict[str, re.Pattern[str]] = {
    aspect: re.compile(pattern, re.IGNORECASE)
    for aspect, pattern in ASPECT_PATTERNS.items()
}


def parse_list_cell(value: Any) -> list[Any]:
    """Converte com segurança uma célula serializada como lista Python (sem eval)."""
    if isinstance(value, list):
        return value
    if value is None:
        return []
    text = str(value).strip()
    if not text or text == "nan":
        return []
    try:
        parsed = ast.literal_eval(text)
        return parsed if isinstance(parsed, list) else []
    except (ValueError, SyntaxError):
        return []


def extract_app_aspects(
    positive_sentences_col,
    negative_sentences_col,
    top_k: int = 5,
    min_mentions: int = 10,
    alpha: float = 2.0,
) -> dict[str, list[dict[str, Any]]]:
    """Extrai características positivas e negativas discriminativas sem LLM.

    Calcula o Log-Odds Ratio suavizado de cada aspecto comparado à taxa base de
    positividade do próprio aplicativo, ponderado por log(1 + menções).
    """
    pos_counts: Counter[str] = Counter()
    neg_counts: Counter[str] = Counter()
    total_pos_sents = 0
    total_neg_sents = 0

    for pos_cell, neg_cell in zip(positive_sentences_col, negative_sentences_col):
        pos_sents = parse_list_cell(pos_cell)
        neg_sents = parse_list_cell(neg_cell)
        total_pos_sents += len(pos_sents)
        total_neg_sents += len(neg_sents)

        for sentence in pos_sents:
            s = str(sentence)
            for aspect, regex in _COMPILED_PATTERNS.items():
                if regex.search(s):
                    pos_counts[aspect] += 1

        for sentence in neg_sents:
            s = str(sentence)
            for aspect, regex in _COMPILED_PATTERNS.items():
                if regex.search(s):
                    neg_counts[aspect] += 1

    total_sents = total_pos_sents + total_neg_sents
    if total_sents == 0:
        return {"positive": [], "negative": [], "all": []}

    base_pos_rate = min(max(total_pos_sents / total_sents, 1e-4), 1 - 1e-4)
    base_log_odds = math.log(base_pos_rate / (1.0 - base_pos_rate))

    scored: list[dict[str, Any]] = []
    for aspect in ASPECT_PATTERNS:
        pos_n = pos_counts[aspect]
        neg_n = neg_counts[aspect]
        total_n = pos_n + neg_n
        if total_n < min_mentions:
            continue

        smoothed_rate = (pos_n + alpha * base_pos_rate) / (total_n + alpha)
        log_odds_lift = math.log(smoothed_rate / (1.0 - smoothed_rate)) - base_log_odds
        score = log_odds_lift * math.log1p(total_n)

        scored.append(
            {
                "aspect": aspect,
                "score": round(score, 2),
                "positive_mentions": pos_n,
                "negative_mentions": neg_n,
                "total_mentions": total_n,
                "approval_pct": round(100.0 * pos_n / total_n, 1),
            }
        )

    positive = sorted(
        [item for item in scored if item["score"] > 0],
        key=lambda x: x["score"],
        reverse=True,
    )[:top_k]

    negative = sorted(
        [item for item in scored if item["score"] < 0],
        key=lambda x: x["score"],
    )[:top_k]

    return {"positive": positive, "negative": negative, "all": scored}


def extract_top_sentences(sentences_col, limit: int = 5) -> list[str]:
    """Extrai até `limit` frases representativas não vazias (sem duplicatas)."""
    selected: list[str] = []
    seen: set[str] = set()

    for cell in sentences_col:
        for sentence in parse_list_cell(cell):
            cleaned = str(sentence).strip()
            if len(cleaned) < 15:
                continue
            key = cleaned.lower()
            if key in seen:
                continue
            seen.add(key)
            selected.append(cleaned)
            if len(selected) >= limit:
                return selected

    return selected

"""Traitement de texte pour l'afar et le somalien.

Ce module n'utilise que la bibliothèque standard : il est importé à la fois par
le moteur IA (interpréteur Python CUDA externe) et par l'interface compilée
(LocalVoiceStudio.exe / .app).

Fonctions principales :
- nettoyage de texte brut importé (UTF-8, caractères de contrôle, espaces) ;
- normalisation orthographique configurable (config/languages/<langue>.json) ;
- conversion des nombres en toutes lettres ;
- application du dictionnaire phonétique personnalisé ;
- découpage en phrases courtes (3 à 15 secondes estimées) ;
- analyse des scripts voix off (paragraphes, phrases, balises [pause:ms]).
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SUPPORTED_LANGUAGES: tuple[str, ...] = ("afar", "somali")

_CONTROL_RE = re.compile(r"[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f​-‏﻿]")
_SPACES_RE = re.compile(r"[ \t  -   　]+")
_PAUSE_RE = re.compile(r"\[\s*pause\s*:\s*(\d+)\s*(?:ms)?\s*\]", re.IGNORECASE)
_NUMBER_RE = re.compile(r"\d{1,3}(?:[  .,]\d{3})+(?![\d])|\d+(?:[.,]\d+)?")


# ---------------------------------------------------------------------------
# Chargement de la configuration linguistique
# ---------------------------------------------------------------------------

def load_language_config(language: str, config_dir: str | Path) -> dict[str, Any]:
    """Charge config/languages/<language>.json et renvoie un dictionnaire."""
    if language not in SUPPORTED_LANGUAGES:
        raise ValueError(f"Langue non prise en charge : {language!r} (attendu : {SUPPORTED_LANGUAGES})")
    path = Path(config_dir) / "languages" / f"{language}.json"
    with path.open("r", encoding="utf-8") as handle:
        cfg: dict[str, Any] = json.load(handle)
    cfg.setdefault("code", language)
    return cfg


# ---------------------------------------------------------------------------
# Nettoyage du texte brut
# ---------------------------------------------------------------------------

def clean_raw_text(text: str) -> str:
    """Nettoie un texte importé : Unicode NFC, caractères invisibles, espaces, lignes vides."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_RE.sub("", text)
    lines = [_SPACES_RE.sub(" ", line).strip() for line in text.split("\n")]
    cleaned: list[str] = []
    blank = False
    for line in lines:
        if line:
            cleaned.append(line)
            blank = False
        elif not blank and cleaned:
            cleaned.append("")
            blank = True
    return "\n".join(cleaned).strip()


# ---------------------------------------------------------------------------
# Nombres en toutes lettres
# ---------------------------------------------------------------------------

def _join(parts: list[str], connector: str) -> str:
    return connector.join(p for p in parts if p).strip()


def _below_thousand(n: int, num: dict[str, Any]) -> str:
    units: list[str] = num["units"]
    tens: list[str] = num["tens"]
    connector: str = num["connector"]
    hundreds, rest = divmod(n, 100)
    parts: list[str] = []
    if hundreds:
        if hundreds == 1:
            parts.append(num["hundred"])
        elif num.get("multiplier_before_hundred", True):
            parts.append(f"{units[hundreds]} {num['hundred']}")
        else:
            parts.append(f"{num['hundred']} {units[hundreds]}")
    if rest:
        ten, unit = divmod(rest, 10)
        if ten == 0:
            parts.append(units[unit])
        elif unit == 0:
            parts.append(tens[ten])
        elif num.get("unit_before_ten", True):
            parts.append(f"{units[unit]}{connector}{tens[ten]}")
        else:
            parts.append(f"{tens[ten]}{connector}{units[unit]}")
    return _join(parts, connector)


def number_to_words(value: int, lang_cfg: dict[str, Any]) -> str:
    """Convertit un entier positif en toutes lettres selon les règles de la langue."""
    num = lang_cfg["numbers"]
    if value == 0:
        return str(num["zero"])
    if value < 0:
        return "minus " + number_to_words(-value, lang_cfg)
    scales = [
        (1_000_000_000, num["billion"]),
        (1_000_000, num["million"]),
        (1_000, num["thousand"]),
    ]
    connector: str = num["connector"]
    parts: list[str] = []
    remaining = value
    for size, word in scales:
        count, remaining = divmod(remaining, size)
        if not count:
            continue
        if count == 1:
            parts.append(word)
        elif num.get("multiplier_before_hundred", True):
            parts.append(f"{_below_thousand(count, num)} {word}")
        else:
            parts.append(f"{word} {_below_thousand(count, num)}")
    if remaining:
        parts.append(_below_thousand(remaining, num))
    return _join(parts, connector)


def _number_match_to_words(token: str, lang_cfg: dict[str, Any]) -> str:
    num = lang_cfg["numbers"]
    compact = re.sub(r"[  ]", "", token)
    # Séparateurs de milliers : 1.000.000 / 1,000 / 1 000
    if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", compact) and len(re.split(r"[.,]", compact)) > 2:
        return number_to_words(int(re.sub(r"[.,]", "", compact)), lang_cfg)
    if re.fullmatch(r"\d{1,3}(?:\d{3})+", compact) and compact != token:
        return number_to_words(int(compact), lang_cfg)
    if re.fullmatch(r"\d+[.,]\d+", compact):
        integer, decimals = re.split(r"[.,]", compact)
        digits = " ".join(number_to_words(int(d), lang_cfg) for d in decimals)
        return f"{number_to_words(int(integer), lang_cfg)} {num['decimal_word']} {digits}"
    return number_to_words(int(compact), lang_cfg)


def expand_numbers(text: str, lang_cfg: dict[str, Any]) -> str:
    """Remplace tous les nombres d'un texte par leur forme écrite."""
    return _NUMBER_RE.sub(lambda m: f" {_number_match_to_words(m.group(0), lang_cfg)} ", text)


# ---------------------------------------------------------------------------
# Dictionnaire phonétique et normalisation
# ---------------------------------------------------------------------------

def apply_phonetic_dictionary(text: str, entries: dict[str, str]) -> str:
    """Remplace les mots du dictionnaire (insensible à la casse, mots entiers, plus longs d'abord)."""
    if not entries:
        return text
    for word in sorted(entries, key=len, reverse=True):
        replacement = entries[word]
        if not word.strip():
            continue
        pattern = re.compile(r"(?<![\w'])" + re.escape(word.strip()) + r"(?![\w'])", re.IGNORECASE)
        text = pattern.sub(replacement, text)
    return text


def normalize_text(
    text: str,
    lang_cfg: dict[str, Any],
    phonetic_entries: dict[str, str] | None = None,
) -> str:
    """Normalise un texte pour l'entraînement ou la synthèse.

    Étapes : dictionnaire phonétique → apostrophes → abréviations → symboles →
    nombres → minuscules → filtrage des caractères → espaces.
    """
    text = clean_raw_text(text).replace("\n", " ")
    text = apply_phonetic_dictionary(text, phonetic_entries or {})
    for apostrophe in lang_cfg.get("apostrophes", []):
        text = text.replace(apostrophe, "'")
    text = text.replace("«", '"').replace("»", '"').replace("“", '"').replace("”", '"')
    text = text.replace("…", ".").replace("–", "-").replace("—", "-")
    lowered = text.lower()
    for abbreviation, expansion in lang_cfg.get("abbreviations", {}).items():
        pattern = re.compile(r"(?<![\w])" + re.escape(abbreviation.lower()) + r"(?![\w])")
        lowered = pattern.sub(f" {expansion} ", lowered)
    text = lowered if lang_cfg.get("lowercase", True) else text
    for symbol, replacement in lang_cfg.get("replacements", {}).items():
        text = text.replace(symbol, replacement)
    text = expand_numbers(text, lang_cfg)
    if lang_cfg.get("lowercase", True):
        text = text.lower()
    # Décomposer les accents étrangers (é → e) tout en gardant les lettres autorisées.
    allowed = set(lang_cfg.get("allowed_characters", "")) | set(lang_cfg.get("punctuations", ""))
    output: list[str] = []
    for char in text:
        if char in allowed:
            output.append(char)
            continue
        decomposed = unicodedata.normalize("NFKD", char)
        base = "".join(c for c in decomposed if not unicodedata.combining(c))
        if base and all(c in allowed for c in base):
            output.append(base)
        elif char.isspace() or char in "\"()[]{}/\\|_*#<>=":
            output.append(" ")
        # Les autres caractères (emoji, alphabets non latins…) sont supprimés.
    text = "".join(output)
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)
    text = re.sub(r"([,.!?;:]){2,}", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = text.strip(" -")
    return text


def unknown_characters(text: str, lang_cfg: dict[str, Any]) -> set[str]:
    """Renvoie les caractères d'un texte normalisé qui ne font pas partie de l'alphabet configuré."""
    allowed = set(lang_cfg.get("allowed_characters", "")) | set(lang_cfg.get("punctuations", "")) | {" "}
    return {c for c in text if c not in allowed}


# ---------------------------------------------------------------------------
# Découpage en phrases
# ---------------------------------------------------------------------------

def estimate_duration(text: str, lang_cfg: dict[str, Any]) -> float:
    """Estime la durée de lecture (secondes) à partir du nombre de caractères."""
    cps = float(lang_cfg.get("chars_per_second", 13.0)) or 13.0
    return len(text.strip()) / cps


def _split_long(sentence: str, max_chars: int) -> list[str]:
    """Coupe une phrase trop longue sur les virgules, puis sur les espaces."""
    if len(sentence) <= max_chars:
        return [sentence]
    pieces: list[str] = []
    current = ""
    for chunk in re.split(r"(?<=[,;:])\s+", sentence):
        candidate = f"{current} {chunk}".strip() if current else chunk
        if len(candidate) <= max_chars:
            current = candidate
            continue
        if current:
            pieces.append(current)
        if len(chunk) <= max_chars:
            current = chunk
            continue
        words = chunk.split()
        current = ""
        for word in words:
            candidate = f"{current} {word}".strip()
            if len(candidate) > max_chars and current:
                pieces.append(current)
                current = word
            else:
                current = candidate
    if current:
        pieces.append(current)
    return pieces


def split_sentences(
    text: str,
    lang_cfg: dict[str, Any],
    min_seconds: float = 3.0,
    max_seconds: float = 15.0,
) -> list[str]:
    """Découpe un texte en phrases dont la durée estimée est comprise entre min et max secondes."""
    cps = float(lang_cfg.get("chars_per_second", 13.0)) or 13.0
    min_chars = int(min_seconds * cps)
    max_chars = int(max_seconds * cps)
    enders = re.escape(lang_cfg.get("sentence_end_punctuation", ".!?"))
    text = clean_raw_text(text)
    raw: list[str] = []
    for paragraph in re.split(r"\n\s*\n|\n", text):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        parts = re.split(rf"(?<=[{enders}])\s+", paragraph)
        for part in parts:
            part = part.strip()
            if part:
                raw.extend(_split_long(part, max_chars))
    merged: list[str] = []
    for sentence in raw:
        if merged and len(merged[-1]) < min_chars and len(merged[-1]) + 1 + len(sentence) <= max_chars:
            merged[-1] = f"{merged[-1]} {sentence}"
        else:
            merged.append(sentence)
    if len(merged) > 1 and len(merged[-1]) < min_chars and len(merged[-2]) + 1 + len(merged[-1]) <= max_chars:
        merged[-2] = f"{merged[-2]} {merged.pop()}"
    return merged


# ---------------------------------------------------------------------------
# Scripts voix off
# ---------------------------------------------------------------------------

@dataclass
class ScriptItem:
    """Élément d'un script voix off : une phrase à synthétiser ou une pause."""

    kind: str  # "sentence" ou "pause"
    text: str = ""
    pause_ms: int = 0
    paragraph: int = 0
    meta: dict[str, Any] = field(default_factory=dict)


def parse_script(
    script: str,
    lang_cfg: dict[str, Any],
    sentence_pause_ms: int = 350,
    paragraph_pause_ms: int = 900,
    max_seconds: float = 15.0,
) -> list[ScriptItem]:
    """Transforme un script en suite de phrases et de pauses.

    - Une ligne vide sépare deux paragraphes (pause longue).
    - La balise [pause:800] insère une pause explicite de 800 ms.
    """
    items: list[ScriptItem] = []
    paragraphs = [p for p in re.split(r"\n\s*\n", clean_raw_text(script)) if p.strip()]
    for p_index, paragraph in enumerate(paragraphs):
        if p_index > 0:
            items.append(ScriptItem(kind="pause", pause_ms=paragraph_pause_ms, paragraph=p_index))
        chunks = _PAUSE_RE.split(paragraph)
        # re.split avec un groupe capturant alterne texte / durée.
        for c_index, chunk in enumerate(chunks):
            if c_index % 2 == 1:
                items.append(ScriptItem(kind="pause", pause_ms=int(chunk), paragraph=p_index))
                continue
            sentences = split_sentences(chunk, lang_cfg, min_seconds=0.0, max_seconds=max_seconds)
            for s_index, sentence in enumerate(sentences):
                if s_index > 0 or (items and items[-1].kind == "sentence"):
                    items.append(ScriptItem(kind="pause", pause_ms=sentence_pause_ms, paragraph=p_index))
                items.append(ScriptItem(kind="sentence", text=sentence, paragraph=p_index))
    return items


def script_items_to_json(items: list[ScriptItem]) -> list[dict[str, Any]]:
    """Sérialise les éléments d'un script (échange UI ↔ moteur)."""
    return [
        {"kind": i.kind, "text": i.text, "pause_ms": i.pause_ms, "paragraph": i.paragraph, "meta": i.meta}
        for i in items
    ]

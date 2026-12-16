"""Génération de voix off : synthèse phrase par phrase, assemblage et export.

Entrée : un fichier JSON d'éléments produit par l'interface (ou par textproc.parse_script) :
    [{"id": 0, "kind": "sentence", "text": "Nabad gelyo.", "seed": 1234},
     {"id": 1, "kind": "pause", "pause_ms": 400}, ...]

Exemples :
    # Pré-écoute (synthèse des phrases manquantes dans le cache)
    python engine/infer_tts.py --model models/somali/amina/vits_run --items items.json --cache-dir cache

    # Régénérer uniquement la phrase 3 puis exporter WAV 48 kHz/24 bits + MP3 + SRT
    python engine/infer_tts.py --model ... --items items.json --cache-dir cache --force-ids 3 \
        --export exports/journal_du_soir

    # Texte direct (script complet découpé automatiquement)
    python engine/infer_tts.py --model ... --script-file texte.txt --export exports/test
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from common import BASE_DIR, emit, fail, log, read_json, run_ffmpeg, write_json
from textproc import parse_script, script_items_to_json
from tts_backend import SynthesisSettings, VoiceModel


def srt_timestamp(seconds: float) -> str:
    millis = int(round(seconds * 1000))
    hours, millis = divmod(millis, 3_600_000)
    minutes, millis = divmod(millis, 60_000)
    secs, millis = divmod(millis, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def write_srt(path: Path, cues: list[tuple[float, float, str]]) -> None:
    lines: list[str] = []
    for index, (start, end, text) in enumerate(cues, start=1):
        lines += [str(index), f"{srt_timestamp(start)} --> {srt_timestamp(end)}", text.strip(), ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def cache_key(model: VoiceModel, normalized: str, settings: SynthesisSettings) -> str:
    payload = json.dumps([model.identity, normalized, round(settings.speed, 3),
                          round(settings.expressivity, 3), settings.seed], ensure_ascii=False)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:20]


def export_timeline(timeline: list[tuple[str, Any]], sr: int, export_base: Path, formats_spec: str,
                    mp3_bitrate: str = "192k") -> tuple[dict[str, str], float]:
    """Assemble phrases et pauses puis exporte en WAV 48 kHz/24 bits, MP3 et SRT.

    ``timeline`` : liste de ("pause", millisecondes) ou ("audio", (tableau float32, texte du sous-titre)).
    Renvoie (chemins produits, durée totale en secondes).
    """
    import soundfile as sf

    parts: list[np.ndarray] = [np.zeros(int(0.25 * sr), dtype=np.float32)]  # petite amorce
    cues: list[tuple[float, float, str]] = []
    position = len(parts[0]) / sr
    for kind, value in timeline:
        if kind == "pause":
            samples = int(sr * value / 1000)
            parts.append(np.zeros(samples, dtype=np.float32))
            position += samples / sr
        else:
            audio, text = value
            start = position
            parts.append(np.asarray(audio, dtype=np.float32))
            position += len(audio) / sr
            cues.append((start, position, text))
    parts.append(np.zeros(int(0.4 * sr), dtype=np.float32))
    full = np.concatenate(parts)
    peak = float(np.max(np.abs(full))) if full.size else 0.0
    if peak > 0:
        full = full * (0.891 / peak)  # crête à -1 dBFS

    export_base.parent.mkdir(parents=True, exist_ok=True)
    formats = {f.strip().lower() for f in formats_spec.split(",") if f.strip()}
    outputs: dict[str, str] = {}
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "voix.wav"
        sf.write(str(raw), full, sr, subtype="FLOAT")
        if "wav" in formats:
            target = export_base.with_suffix(".wav")
            # Rééchantillonnage vers 48 kHz (filtre long) et PCM 24 bits « broadcast ».
            run_ffmpeg(["-i", str(raw), "-af", "aresample=48000:filter_size=64:cutoff=0.97",
                        "-ar", "48000", "-c:a", "pcm_s24le", str(target)])
            outputs["wav"] = str(target.resolve())
        if "mp3" in formats:
            target = export_base.with_suffix(".mp3")
            run_ffmpeg(["-i", str(raw), "-ar", "48000", "-c:a", "libmp3lame", "-b:a", mp3_bitrate, str(target)])
            outputs["mp3"] = str(target.resolve())
    if "srt" in formats:
        target = export_base.with_suffix(".srt")
        write_srt(target, cues)
        outputs["srt"] = str(target.resolve())
    return outputs, len(full) / sr


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthèse voix off afar / somalien")
    parser.add_argument("--model", required=True, help="Dossier du run (config.json + .pth) ou fichier .pth")
    parser.add_argument("--language", choices=["afar", "somali"], default=None)
    parser.add_argument("--db", default=None, help="Base SQLite (dictionnaire phonétique)")
    parser.add_argument("--config-dir", default=str(BASE_DIR / "config"))
    parser.add_argument("--items", default=None, help="Fichier JSON des éléments à synthétiser")
    parser.add_argument("--script-file", default=None, help="Fichier texte brut à découper automatiquement")
    parser.add_argument("--cache-dir", default=str(BASE_DIR / "exports" / "_cache"))
    parser.add_argument("--force-ids", default="", help="Identifiants de phrases à régénérer (ex. 3,5)")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--expressivity", type=float, default=0.5)
    parser.add_argument("--sentence-pause-ms", type=int, default=350)
    parser.add_argument("--paragraph-pause-ms", type=int, default=900)
    parser.add_argument("--export", default=None, help="Chemin de sortie sans extension (crée .wav, .mp3, .srt)")
    parser.add_argument("--formats", default="wav,mp3,srt")
    parser.add_argument("--mp3-bitrate", default="192k")
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    args = parser.parse_args()

    if not args.items and not args.script_file:
        fail("Indiquez --items ou --script-file")

    try:
        log("Chargement du modèle…")
        model = VoiceModel(args.model, args.language, args.device, args.db, args.config_dir)
    except Exception as exc:  # noqa: BLE001
        fail(f"Impossible de charger le modèle : {exc}")
        return
    emit("model_loaded", checkpoint=str(model.checkpoint_path), language=model.language,
         sample_rate=model.sample_rate, device=model.device)

    if args.items:
        items: list[dict[str, Any]] = read_json(args.items)
    else:
        script = Path(args.script_file).read_text(encoding="utf-8")
        parsed = parse_script(script, model.lang_cfg, args.sentence_pause_ms, args.paragraph_pause_ms)
        items = script_items_to_json(parsed)
        for index, item in enumerate(items):
            item["id"] = index

    forced = {int(x) for x in args.force_ids.split(",") if x.strip().isdigit()}
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    sentences = [it for it in items if it.get("kind") == "sentence"]
    timeline: list[tuple[str, Any]] = []
    done = 0
    for item in items:
        if item.get("kind") == "pause":
            timeline.append(("pause", int(item.get("pause_ms", 0))))
            continue
        if item.get("kind") != "sentence":
            continue
        settings = SynthesisSettings(
            speed=float(item.get("speed", args.speed)),
            expressivity=float(item.get("expressivity", args.expressivity)),
            seed=int(item.get("seed", 1234)),
        )
        normalized = model.normalize(item.get("text", ""))
        key = cache_key(model, normalized, settings)
        wav_path = cache_dir / f"{key}.wav"
        import soundfile as sf

        if wav_path.is_file() and int(item.get("id", -1)) not in forced:
            audio, _ = sf.read(str(wav_path), dtype="float32")
            cached = True
        else:
            audio, normalized = model.synthesize(normalized, settings, already_normalized=True)
            sf.write(str(wav_path), audio, model.sample_rate, subtype="FLOAT")
            cached = False
        done += 1
        duration = len(audio) / model.sample_rate
        emit("sentence", id=item.get("id"), path=str(wav_path.resolve()), duration=round(duration, 3),
             normalized=normalized, cached=cached, current=done, total=len(sentences))
        timeline.append(("audio", (audio, item.get("text", ""))))

    if not args.export:
        emit("preview_done", count=done)
        return

    outputs, duration = export_timeline(timeline, model.sample_rate, Path(args.export), args.formats,
                                        args.mp3_bitrate)
    write_json(Path(args.export).with_suffix(".json"), {"model": str(model.checkpoint_path), "items": items,
                                                        "duration": duration, "outputs": outputs})
    emit("export_done", outputs=outputs, duration=round(duration, 2))


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001
        fail(f"{exc.__class__.__name__} : {exc}")
        sys.exit(1)

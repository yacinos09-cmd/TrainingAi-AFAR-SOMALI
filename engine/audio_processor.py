"""Préparation audio : conversion FFmpeg, normalisation du volume et découpage Silero VAD.

Exemple :
    python engine/audio_processor.py --inputs a.mp3 b.m4a --out-dir datasets/_work/somali/amina \
        --sample-rate 22050 --manifest datasets/_work/somali/amina/manifest_123.json

Pour chaque fichier :
1. conversion en WAV mono 16 bits (22050 ou 24000 Hz) avec filtre passe-haut et
   normalisation EBU R128 (loudnorm) ;
2. détection de la parole avec Silero VAD ;
3. regroupement des zones de parole en segments de 3 à 15 secondes ;
4. écriture des segments dans <out-dir>/segments/ et d'un manifeste JSON lu par l'interface.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from common import emit, fail, log, run_ffmpeg, write_json

VAD_SAMPLE_RATE = 16000


@dataclass
class Span:
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


def safe_stem(path: Path) -> str:
    """Nom de fichier sûr et unique (évite les collisions entre dossiers)."""
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", path.stem).strip("_")[:40] or "audio"
    digest = hashlib.sha1(str(path.resolve()).encode("utf-8")).hexdigest()[:6]
    return f"{stem}_{digest}"


def convert(source: Path, target: Path, sample_rate: int, normalize: bool) -> None:
    """Convertit n'importe quel format audio en WAV mono PCM 16 bits."""
    filters = ["highpass=f=60"]
    if normalize:
        filters.append("loudnorm=I=-20:TP=-1.5:LRA=11")
    target.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg([
        "-i", str(source),
        "-vn", "-ac", "1",
        "-af", ",".join(filters),
        "-ar", str(sample_rate),
        "-c:a", "pcm_s16le",
        str(target),
    ])


def load_wav(path: Path) -> tuple[np.ndarray, int]:
    import soundfile as sf

    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio, int(sr)


def detect_speech(
    audio: np.ndarray,
    sample_rate: int,
    vad_model: object,
    threshold: float,
    min_silence_ms: int,
    pad_ms: int,
    max_seconds: float,
) -> list[Span]:
    """Renvoie les zones de parole détectées par Silero VAD (en secondes)."""
    import torch
    import torchaudio.functional as AF
    from silero_vad import get_speech_timestamps

    tensor = torch.from_numpy(audio)
    if sample_rate != VAD_SAMPLE_RATE:
        tensor = AF.resample(tensor, sample_rate, VAD_SAMPLE_RATE)
    stamps = get_speech_timestamps(
        tensor,
        vad_model,
        threshold=threshold,
        sampling_rate=VAD_SAMPLE_RATE,
        min_speech_duration_ms=250,
        max_speech_duration_s=max_seconds,
        min_silence_duration_ms=min_silence_ms,
        speech_pad_ms=pad_ms,
    )
    total = len(audio) / sample_rate
    return [
        Span(max(0.0, s["start"] / VAD_SAMPLE_RATE), min(total, s["end"] / VAD_SAMPLE_RATE))
        for s in stamps
    ]


def group_spans(spans: list[Span], min_seconds: float, max_seconds: float, merge_gap: float) -> list[Span]:
    """Regroupe les zones de parole voisines pour obtenir des segments de min à max secondes."""
    groups: list[Span] = []
    current: Span | None = None
    for span in spans:
        if current and span.end - current.start <= max_seconds and span.start - current.end <= merge_gap:
            current.end = span.end
            continue
        if current:
            groups.append(current)
        current = Span(span.start, span.end)
    if current:
        groups.append(current)

    # Second passage : fusionner les segments trop courts avec un voisin si possible.
    result: list[Span] = []
    index = 0
    while index < len(groups):
        group = groups[index]
        if group.duration < min_seconds:
            nxt = groups[index + 1] if index + 1 < len(groups) else None
            if nxt and nxt.end - group.start <= max_seconds and nxt.start - group.end <= merge_gap * 2:
                groups[index + 1] = Span(group.start, nxt.end)
                index += 1
                continue
            if result and group.end - result[-1].start <= max_seconds and group.start - result[-1].end <= merge_gap * 2:
                result[-1].end = group.end
                index += 1
                continue
            if group.duration < 1.0:
                index += 1  # trop court pour l'entraînement : ignoré
                continue
        result.append(group)
        index += 1
    return result


def process_file(source: Path, args: argparse.Namespace, vad_model: object | None) -> dict[str, object]:
    out_dir = Path(args.out_dir)
    stem = safe_stem(source)
    converted = out_dir / "converted" / f"{stem}.wav"
    convert(source, converted, args.sample_rate, not args.no_normalize)
    audio, sr = load_wav(converted)
    duration = len(audio) / sr
    if vad_model is None:
        spans = [Span(0.0, duration)] if duration >= 1.0 else []
    else:
        spans = detect_speech(audio, sr, vad_model, args.threshold, args.min_silence_ms, args.pad_ms,
                              args.max_seconds)
        spans = group_spans(spans, args.min_seconds, args.max_seconds, args.merge_gap)

    import soundfile as sf

    seg_dir = out_dir / "segments"
    seg_dir.mkdir(parents=True, exist_ok=True)
    segments = []
    fade = int(0.01 * sr)
    for index, span in enumerate(spans):
        start = int(span.start * sr)
        end = int(span.end * sr)
        chunk = audio[start:end].copy()
        if len(chunk) > 2 * fade > 0:
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            chunk[:fade] *= ramp
            chunk[-fade:] *= ramp[::-1]
        seg_path = seg_dir / f"{stem}_{index:04d}.wav"
        sf.write(str(seg_path), chunk, sr, subtype="PCM_16")
        segments.append({
            "path": str(seg_path.resolve()),
            "start": round(span.start, 3),
            "end": round(span.end, 3),
            "duration": round(len(chunk) / sr, 3),
        })
    return {
        "source": str(source.resolve()),
        "converted": str(converted.resolve()),
        "duration": round(duration, 3),
        "sample_rate": sr,
        "segments": segments,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Conversion + découpage VAD des fichiers audio")
    parser.add_argument("--inputs", nargs="+", required=True, help="Fichiers audio (.wav .mp3 .m4a .flac …)")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--manifest", required=True, help="Chemin du manifeste JSON produit")
    parser.add_argument("--sample-rate", type=int, default=22050, choices=[16000, 22050, 24000, 44100, 48000])
    parser.add_argument("--no-normalize", action="store_true", help="Désactive la normalisation loudnorm")
    parser.add_argument("--no-vad", action="store_true", help="Ne pas découper (1 fichier = 1 segment)")
    parser.add_argument("--threshold", type=float, default=0.5, help="Seuil de détection Silero VAD (0-1)")
    parser.add_argument("--min-silence-ms", type=int, default=300)
    parser.add_argument("--pad-ms", type=int, default=120)
    parser.add_argument("--min-seconds", type=float, default=3.0)
    parser.add_argument("--max-seconds", type=float, default=15.0)
    parser.add_argument("--merge-gap", type=float, default=0.6, help="Silence max (s) pour fusionner deux zones")
    args = parser.parse_args()

    vad_model = None
    if not args.no_vad:
        try:
            from silero_vad import load_silero_vad

            log("Chargement de Silero VAD…")
            vad_model = load_silero_vad()
        except Exception as exc:  # noqa: BLE001
            fail(f"Impossible de charger Silero VAD : {exc}")

    results = []
    errors = []
    total = len(args.inputs)
    for position, raw in enumerate(args.inputs, start=1):
        source = Path(raw)
        emit("progress", current=position - 1, total=total, message=f"Traitement de {source.name}")
        try:
            if not source.is_file():
                raise FileNotFoundError(f"Fichier introuvable : {source}")
            result = process_file(source, args, vad_model)
            results.append(result)
            log(f"✔ {source.name} : {result['duration']:.1f} s → {len(result['segments'])} segment(s)")
        except Exception as exc:  # noqa: BLE001 - on continue avec les autres fichiers
            errors.append({"source": str(source), "error": str(exc)})
            log(f"✘ {source.name} : {exc}")
    emit("progress", current=total, total=total, message="Terminé")
    write_json(args.manifest, {"files": results, "errors": errors, "sample_rate": args.sample_rate})
    emit("audio_done", manifest=str(Path(args.manifest).resolve()), files=len(results), errors=len(errors),
         segments=sum(len(r["segments"]) for r in results))
    sys.exit(0 if results or not errors else 2)


if __name__ == "__main__":
    main()

"""API REST locale pour générer des voix off depuis d'autres postes du réseau.

Lancement (fait par l'interface, onglet Studio) :
    python engine/server.py --host 0.0.0.0 --port 8080

Points d'accès :
    GET  /health                 → état du serveur
    GET  /models                 → modèles disponibles
    POST /synthesize             → audio (wav 48 kHz/24 bits ou mp3) d'un script complet
    POST /subtitles              → fichier .srt correspondant au même script

Exemple depuis un autre PC :
    curl -X POST http://IP_DU_PC:8080/synthesize -H "Content-Type: application/json" \
         -d '{"model": "somali/amina/vits_somali_amina-...", "text": "Nabad gelyo.", "format": "mp3"}' \
         -o voix.mp3
"""

from __future__ import annotations

import argparse
import tempfile
import threading
from pathlib import Path
from typing import Any

from common import BASE_DIR, emit, log
from infer_tts import export_timeline
from textproc import parse_script
from tts_backend import SynthesisSettings, VoiceModel, list_models

try:
    import uvicorn
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import FileResponse
    from pydantic import BaseModel, Field
    from starlette.background import BackgroundTask
except ImportError as exc:  # pragma: no cover - dépend de l'environnement
    raise SystemExit(f"FastAPI/uvicorn manquant : {exc}. Installez requirements-engine.txt.") from exc


class SynthesisRequest(BaseModel):
    model: str = Field(..., description="Identifiant renvoyé par /models")
    text: str = Field(..., min_length=1, max_length=50_000)
    speed: float = Field(1.0, ge=0.5, le=2.0)
    expressivity: float = Field(0.5, ge=0.0, le=1.0)
    sentence_pause_ms: int = Field(350, ge=0, le=5000)
    paragraph_pause_ms: int = Field(900, ge=0, le=10000)
    format: str = Field("wav", pattern="^(wav|mp3)$")
    seed: int = 1234


def create_app(models_dir: Path, db_path: Path | None, device: str) -> FastAPI:
    app = FastAPI(title="LocalVoiceStudio API", version="1.0.0",
                  description="Synthèse vocale afar / somalien hors ligne")
    cache: dict[str, VoiceModel] = {}
    cache_lock = threading.Lock()

    def get_model(model_id: str) -> VoiceModel:
        available = {m["id"]: m for m in list_models(models_dir)}
        if model_id not in available:
            raise HTTPException(404, f"Modèle inconnu : {model_id}")
        with cache_lock:
            if model_id not in cache:
                log(f"Chargement du modèle {model_id}…")
                cache[model_id] = VoiceModel(available[model_id]["path"], available[model_id]["language"],
                                             device, db_path)
            return cache[model_id]

    def render(request: SynthesisRequest, formats: str) -> tuple[dict[str, str], tempfile.TemporaryDirectory]:
        model = get_model(request.model)
        items = parse_script(request.text, model.lang_cfg, request.sentence_pause_ms, request.paragraph_pause_ms)
        settings = SynthesisSettings(request.speed, request.expressivity, request.seed)
        timeline: list[tuple[str, Any]] = []
        for item in items:
            if item.kind == "pause":
                timeline.append(("pause", item.pause_ms))
            else:
                audio, _ = model.synthesize(item.text, settings)
                timeline.append(("audio", (audio, item.text)))
        tmp = tempfile.TemporaryDirectory()
        outputs, _ = export_timeline(timeline, model.sample_rate, Path(tmp.name) / "voix_off", formats)
        return outputs, tmp

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "models_loaded": list(cache.keys())}

    @app.get("/models")
    def models() -> list[dict[str, Any]]:
        return list_models(models_dir)

    @app.post("/synthesize")
    def synthesize(request: SynthesisRequest) -> FileResponse:
        outputs, tmp = render(request, request.format)
        path = outputs[request.format]
        media = "audio/wav" if request.format == "wav" else "audio/mpeg"
        return FileResponse(path, media_type=media, filename=f"voix_off.{request.format}",
                            background=BackgroundTask(tmp.cleanup))

    @app.post("/subtitles")
    def subtitles(request: SynthesisRequest) -> FileResponse:
        outputs, tmp = render(request, "srt")
        return FileResponse(outputs["srt"], media_type="application/x-subrip", filename="voix_off.srt",
                            background=BackgroundTask(tmp.cleanup))

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Serveur REST LocalVoiceStudio")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--models-dir", default=str(BASE_DIR / "models"))
    parser.add_argument("--db", default=str(BASE_DIR / "data" / "localvoice.db"))
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    args = parser.parse_args()
    db = Path(args.db) if Path(args.db).is_file() else None
    app = create_app(Path(args.models_dir), db, args.device)
    emit("server_started", host=args.host, port=args.port)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()

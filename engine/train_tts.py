"""Entraînement / affinage d'un modèle TTS VITS (Coqui TTS) en afar ou en somalien.

Pourquoi VITS ? Le modèle travaille directement sur les caractères : il n'a pas
besoin de phonémiseur, ce qui le rend adapté aux langues peu dotées comme l'afar
et le somalien (alphabets latins avec c, x, q, dh, apostrophe…). Il produit
directement l'onde sonore (pas de vocodeur séparé) et s'affine à partir d'un
checkpoint existant (par ex. un modèle somalien pour démarrer un modèle afar).

Fonctionnement piloté par l'interface :
- événements ``@@EVENT`` sur la sortie standard (progression, pertes, checkpoints) ;
- fichier ``metrics.json`` dans le dossier du run (relu par l'interface) ;
- fichier drapeau ``STOP`` : sauvegarde d'un checkpoint puis arrêt propre
  (utilisé par « Pause » et « Arrêter ») ;
- reprise d'un run avec ``--continue-path``.

Exemple :
    python engine/train_tts.py --dataset-dir datasets/somali_amina_20261216 \
        --language somali --speaker amina --output-dir models/somali/amina \
        --epochs 300 --batch-size 16 --precision fp16
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

from common import BASE_DIR, emit, fail, log, read_json, select_device, write_json

STOP_FLAG_NAME = "STOP"


# ---------------------------------------------------------------------------
# Paramètres
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Entraînement VITS afar / somalien")
    parser.add_argument("--dataset-dir", help="Dossier contenant metadata.csv, wavs/ et dataset_info.json")
    parser.add_argument("--language", choices=["afar", "somali"])
    parser.add_argument("--speaker", default="speaker")
    parser.add_argument("--output-dir", help="Dossier racine des runs (ex. models/somali/amina)")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--config-dir", default=str(BASE_DIR / "config"))
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=1,
                        help="Accumulation de gradient (VITS utilise 2 optimiseurs : forcé à 1)")
    parser.add_argument("--lr", type=float, default=2e-4, help="Taux d'apprentissage générateur et discriminateur")
    parser.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="fp16")
    parser.add_argument("--num-workers", type=int, default=0 if os.name == "nt" else 2)
    parser.add_argument("--save-every-epochs", type=int, default=5)
    parser.add_argument("--keep-checkpoints", type=int, default=3)
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--restore-path", default=None, help="Checkpoint .pth de base pour l'affinage")
    parser.add_argument("--continue-path", default=None, help="Dossier d'un run à reprendre")
    parser.add_argument("--test-sentence", default=None, help="Phrase utilisée pour les échantillons audio")
    parser.add_argument("--max-audio-seconds", type=float, default=15.0)
    parser.add_argument("--min-audio-seconds", type=float, default=0.8)
    args = parser.parse_args()
    if not args.continue_path and not (args.dataset_dir and args.language and args.output_dir):
        parser.error("--dataset-dir, --language et --output-dir sont requis (sauf avec --continue-path)")
    return args


# ---------------------------------------------------------------------------
# Construction de la configuration VITS
# ---------------------------------------------------------------------------

def collect_characters(metadata_path: Path, lang_cfg: dict[str, Any]) -> tuple[str, str]:
    """Construit l'alphabet du modèle à partir de la langue et des textes du dataset."""
    punctuations = "".join(dict.fromkeys(lang_cfg.get("punctuations", "!,.:;? -")))
    letters = set(lang_cfg.get("allowed_characters", ""))
    with metadata_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            cols = line.rstrip("\n").split("|")
            if len(cols) >= 3:
                letters.update(cols[2].lower())
    letters -= set(punctuations)
    letters.discard("\n")
    return "".join(sorted(letters)), punctuations


def build_config(args: argparse.Namespace, dataset_dir: Path, lang_cfg: dict[str, Any], info: dict[str, Any]):
    from TTS.config.shared_configs import BaseAudioConfig, BaseDatasetConfig
    from TTS.tts.configs.shared_configs import CharactersConfig
    from TTS.tts.configs.vits_config import VitsConfig

    sample_rate = int(info.get("sample_rate", 22050))
    characters, punctuations = collect_characters(dataset_dir / "metadata.csv", lang_cfg)
    dataset_config = BaseDatasetConfig(
        formatter="ljspeech",
        dataset_name=f"{args.language}_{args.speaker}",
        meta_file_train="metadata.csv",
        path=str(dataset_dir),
        language=args.language,
    )
    audio_config = BaseAudioConfig(
        sample_rate=sample_rate,
        fft_size=1024,
        win_length=1024,
        hop_length=256,
        num_mels=80,
        mel_fmin=0,
        mel_fmax=None,
    )
    test_sentence = args.test_sentence or info.get("test_sentence") or (
        "Nabad gelyo, kani waa tijaabo cod." if args.language == "somali" else "Nagay, tah cododdal tijaabo."
    )
    use_mixed = args.precision in ("fp16", "bf16")
    config = VitsConfig(
        audio=audio_config,
        run_name=args.run_name or f"vits_{args.language}_{args.speaker}",
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        batch_group_size=5,
        num_loader_workers=args.num_workers,
        num_eval_loader_workers=max(0, min(args.num_workers, 2)),
        run_eval=True,
        test_delay_epochs=-1,
        epochs=args.epochs,
        text_cleaner="basic_cleaners",
        use_phonemes=False,
        characters=CharactersConfig(
            characters_class="TTS.tts.models.vits.VitsCharacters",
            pad="<PAD>",
            eos="<EOS>",
            bos="<BOS>",
            blank="<BLNK>",
            characters=characters,
            punctuations=punctuations,
            phonemes=None,
            is_unique=True,
            is_sorted=True,
        ),
        add_blank=True,
        compute_input_seq_cache=True,
        print_step=25,
        print_eval=False,
        mixed_precision=use_mixed,
        precision=args.precision if use_mixed else "fp16",
        lr_gen=args.lr,
        lr_disc=args.lr,
        output_path=str(Path(args.output_dir).resolve()),
        datasets=[dataset_config],
        cudnn_benchmark=False,
        test_sentences=[[test_sentence]],
        save_n_checkpoints=args.keep_checkpoints,
        save_best_after=0,
        dashboard_logger="tensorboard",
        max_audio_len=int(args.max_audio_seconds * sample_rate),
        min_audio_len=int(args.min_audio_seconds * sample_rate),
    )
    return config


# ---------------------------------------------------------------------------
# Suivi de l'entraînement (callbacks Coqui Trainer)
# ---------------------------------------------------------------------------

class TrainingMonitor:
    """Publie la progression vers l'interface et gère pause / arrêt / échantillons."""

    def __init__(self, run_info: dict[str, Any], sample_text: str, language: str) -> None:
        self.run_info = run_info
        self.sample_text = sample_text
        self.language = language
        self.run_dir: Path | None = None
        self.metrics: dict[str, Any] = {}
        self.seen_checkpoints: set[str] = set()
        self.epoch_start = time.time()
        self.stop_requested = False
        self.completed_epochs = 0

    # --- utilitaires -------------------------------------------------------
    @property
    def metrics_path(self) -> Path:
        assert self.run_dir is not None
        return self.run_dir / "metrics.json"

    @property
    def stop_flag(self) -> Path:
        assert self.run_dir is not None
        return self.run_dir / STOP_FLAG_NAME

    def save_metrics(self) -> None:
        if self.run_dir is not None:
            write_json(self.metrics_path, self.metrics)

    @staticmethod
    def _avg(values: dict[str, Any] | None, *keys: str) -> float | None:
        if not values:
            return None
        for key in keys:
            if key in values and values[key] is not None:
                try:
                    number = float(values[key])
                except (TypeError, ValueError):
                    continue
                if math.isfinite(number):
                    return number
        return None

    # --- callbacks ---------------------------------------------------------
    def on_init_end(self, trainer: Any) -> None:
        self.run_dir = Path(trainer.output_path)
        if self.stop_flag.exists():
            self.stop_flag.unlink()
        if self.metrics_path.exists():
            try:
                self.metrics = read_json(self.metrics_path)
            except (OSError, json.JSONDecodeError):
                self.metrics = {}
        self.metrics.setdefault("history", [])
        self.metrics.setdefault("samples", [])
        self.metrics.update(self.run_info)
        self.metrics.update({"status": "running", "run_dir": str(self.run_dir),
                             "total_epochs": trainer.config.epochs, "updated": time.time()})
        self.seen_checkpoints = set(glob.glob(str(self.run_dir / "*.pth")))
        self.completed_epochs = int(trainer.epochs_done)
        self.save_metrics()
        write_json(self.run_dir / "lvs_run.json", self.run_info)
        emit("run_started", run_dir=str(self.run_dir), total_epochs=trainer.config.epochs,
             start_epoch=trainer.epochs_done)

    def on_epoch_start(self, trainer: Any) -> None:
        self.epoch_start = time.time()
        emit("epoch_start", epoch=self.completed_epochs + 1, total_epochs=trainer.config.epochs)

    def on_train_step_end(self, trainer: Any) -> None:
        if trainer.total_steps_done % 10 == 0:
            values = trainer.keep_avg_train.avg_values if trainer.keep_avg_train else {}
            emit("step", step=trainer.total_steps_done, epoch=trainer.epochs_done + 1,
                 loss=self._avg(values, "avg_loss_mel", "avg_loss_1", "avg_loss"))
        if self.run_dir is not None and self.stop_flag.exists():
            mode = self.stop_flag.read_text(encoding="utf-8").strip() or "pause"
            self.stop_flag.unlink(missing_ok=True)
            self.stop_requested = True
            self.metrics["status"] = "paused" if mode == "pause" else "stopped"
            self.save_metrics()
            emit("stopping", mode=mode, message="Sauvegarde du checkpoint puis arrêt…")
            raise KeyboardInterrupt

    def on_epoch_end(self, trainer: Any) -> None:
        train_values = trainer.keep_avg_train.avg_values if trainer.keep_avg_train else {}
        eval_values = trainer.keep_avg_eval.avg_values if trainer.keep_avg_eval else {}
        epoch = trainer.epochs_done + 1
        self.completed_epochs = epoch
        entry = {
            "epoch": epoch,
            "step": trainer.total_steps_done,
            "train_loss": self._avg(train_values, "avg_loss_mel", "avg_loss_1", "avg_loss"),
            "eval_loss": self._avg(eval_values, "avg_loss_mel", "avg_loss_1", "avg_loss"),
            "train_gen": self._avg(train_values, "avg_loss_gen", "avg_loss_1"),
            "train_disc": self._avg(train_values, "avg_loss_disc", "avg_loss_0"),
            "seconds": round(time.time() - self.epoch_start, 1),
        }
        self.metrics["history"].append(entry)
        self.metrics.update({"epoch": epoch, "step": trainer.total_steps_done, "updated": time.time()})
        emit("epoch_end", total_epochs=trainer.config.epochs, **entry)
        self._check_new_checkpoints(trainer)
        self.save_metrics()

    def on_keyboard_interrupt(self, trainer: Any) -> None:
        checkpoint = self._latest_checkpoint()
        self.metrics["last_checkpoint"] = checkpoint
        if self.metrics.get("status") == "running":
            self.metrics["status"] = "paused"
        self.save_metrics()
        emit("stopped", status=self.metrics["status"], checkpoint=checkpoint,
             run_dir=str(self.run_dir) if self.run_dir else None)

    # --- checkpoints et échantillons --------------------------------------
    def _latest_checkpoint(self) -> str | None:
        if self.run_dir is None:
            return None
        files = sorted(glob.glob(str(self.run_dir / "*.pth")), key=os.path.getmtime)
        return files[-1] if files else None

    def _check_new_checkpoints(self, trainer: Any) -> None:
        assert self.run_dir is not None
        current = set(glob.glob(str(self.run_dir / "*.pth")))
        new_files = sorted(current - self.seen_checkpoints, key=os.path.getmtime)
        self.seen_checkpoints = current
        if not new_files:
            return
        for path in new_files:
            emit("checkpoint", path=path, epoch=trainer.epochs_done + 1, step=trainer.total_steps_done,
                 best=Path(path).name.startswith("best_model"))
        self.metrics["last_checkpoint"] = new_files[-1]
        # Un échantillon par checkpoint périodique (pas à chaque amélioration du « best model »).
        periodic = [p for p in new_files if Path(p).name.startswith("checkpoint_")]
        if periodic:
            self._generate_sample(trainer, Path(periodic[-1]).stem)

    def _generate_sample(self, trainer: Any, label: str) -> None:
        """Synthétise la phrase test avec le modèle courant et l'enregistre dans samples/."""
        assert self.run_dir is not None
        import soundfile as sf
        import torch

        model = trainer.model
        try:
            was_training = model.training
            model.eval()
            with torch.no_grad():
                outputs = model.synthesize(self.sample_text, language=None)
            if was_training:
                model.train()
            wav = outputs["wav"]
            if hasattr(wav, "detach"):
                wav = wav.detach().cpu().numpy()
            sample_dir = self.run_dir / "samples"
            sample_dir.mkdir(exist_ok=True)
            sample_path = sample_dir / f"{label}_epoch{trainer.epochs_done + 1:04d}.wav"
            sf.write(str(sample_path), wav.squeeze(), trainer.config.audio.sample_rate, subtype="PCM_16")
            self.metrics["samples"].append({"path": str(sample_path), "epoch": trainer.epochs_done + 1,
                                            "text": self.sample_text})
            emit("sample", path=str(sample_path), epoch=trainer.epochs_done + 1, text=self.sample_text)
        except Exception as exc:  # noqa: BLE001 - un échantillon raté ne doit pas stopper l'entraînement
            model.train()
            log(f"[avertissement] Échantillon non généré : {exc}")


# ---------------------------------------------------------------------------
# Programme principal
# ---------------------------------------------------------------------------

def is_oom(exc: BaseException) -> bool:
    text = str(exc).lower()
    return "out of memory" in text or "cuda error: out of memory" in text or exc.__class__.__name__ == "OutOfMemoryError"


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from textproc import load_language_config

    try:
        import torch
        from trainer import Trainer, TrainerArgs
        from TTS.config import load_config
        from TTS.tts.datasets import load_tts_samples
        from TTS.tts.models.vits import Vits
    except ImportError as exc:
        fail(f"Dépendances IA manquantes ({exc}). Lancez le script d'installation de l'environnement.")
        return

    device = select_device(args.device)
    if device != "cuda":
        # Le Trainer choisit lui-même CUDA s'il est visible : on le masque si l'utilisateur veut un autre périphérique.
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if device == "cpu" and args.precision != "fp32":
        log("Précision mixte indisponible sur CPU : passage en fp32.")
        args.precision = "fp32"
    if args.precision == "bf16" and device == "cuda" and not torch.cuda.is_bf16_supported():
        log("bf16 non pris en charge par ce GPU : passage en fp16.")
        args.precision = "fp16"
    if args.grad_accum != 1:
        log("Remarque : VITS entraîne générateur et discriminateur avec 2 optimiseurs ; Coqui Trainer "
            "n'autorise pas l'accumulation de gradient dans ce cas. Valeur forcée à 1.")
        args.grad_accum = 1
    emit("device", device=device, precision=args.precision,
         gpu=torch.cuda.get_device_name(0) if device == "cuda" else None)

    if args.continue_path:
        run_dir = Path(args.continue_path).resolve()
        config_path = run_dir / "config.json"
        if not config_path.is_file():
            fail(f"config.json introuvable dans {run_dir}")
        # On met à jour le nombre d'époques / batch avant que le Trainer ne relise la config.
        raw = read_json(config_path)
        raw["epochs"] = max(int(raw.get("epochs", args.epochs)), args.epochs)
        raw["batch_size"] = args.batch_size
        raw["eval_batch_size"] = args.eval_batch_size
        if device == "cpu":
            raw["mixed_precision"] = False
        write_json(config_path, raw)
        config = load_config(str(config_path))
        run_info = read_json(run_dir / "lvs_run.json") if (run_dir / "lvs_run.json").is_file() else {}
        language = run_info.get("language", args.language or "somali")
        dataset_dir = Path(config.datasets[0]["path"])
        trainer_args = TrainerArgs(continue_path=str(run_dir), grad_accum_steps=1)
        output_path = str(run_dir)
    else:
        dataset_dir = Path(args.dataset_dir).resolve()
        if not (dataset_dir / "metadata.csv").is_file():
            fail(f"metadata.csv introuvable dans {dataset_dir}")
        info = read_json(dataset_dir / "dataset_info.json") if (dataset_dir / "dataset_info.json").is_file() else {}
        language = args.language
        lang_cfg = load_language_config(language, args.config_dir)
        config = build_config(args, dataset_dir, lang_cfg, info)
        run_info = {"language": language, "speaker": args.speaker, "dataset_dir": str(dataset_dir),
                    "base_model": args.restore_path, "engine": "coqui-vits"}
        trainer_args = TrainerArgs(restore_path=args.restore_path or "", grad_accum_steps=1)
        output_path = config.output_path

    # Chargement des échantillons (avec découpage train / validation).
    with (dataset_dir / "metadata.csv").open("r", encoding="utf-8") as handle:
        count = sum(1 for line in handle if line.strip())
    if count < 10:
        fail(f"Dataset trop petit ({count} phrases). Il faut au moins 10 segments validés "
             "(idéalement 1 à 3 heures d'audio propre pour une voix de qualité).")
    # Valeur > 1 = nombre absolu de phrases de validation (une valeur de 1 serait lue comme « 100 % »).
    eval_size = max(2, min(50, int(count * 0.03)))
    train_samples, eval_samples = load_tts_samples(config, eval_split=True, eval_split_size=eval_size)
    emit("dataset", train=len(train_samples), eval=len(eval_samples), path=str(dataset_dir))

    model = Vits(config)
    sample_text = config.test_sentences[0][0] if config.test_sentences else "test"
    monitor = TrainingMonitor(run_info, sample_text, language)
    callbacks = {
        "on_init_end": monitor.on_init_end,
        "on_epoch_start": monitor.on_epoch_start,
        "on_train_step_end": monitor.on_train_step_end,
        "on_epoch_end": monitor.on_epoch_end,
        "on_keyboard_interrupt": monitor.on_keyboard_interrupt,
    }
    # Sauvegarde d'un checkpoint toutes les N époques.
    steps_per_epoch = max(1, math.ceil(len(train_samples) / max(1, config.batch_size)))
    config.save_step = max(1, steps_per_epoch * max(1, args.save_every_epochs))
    config.save_on_interrupt = True

    try:
        trainer = Trainer(
            trainer_args,
            config,
            output_path,
            model=model,
            train_samples=train_samples,
            eval_samples=eval_samples,
            parse_command_line_args=False,
            callbacks=callbacks,
        )
        trainer.fit()
    except SystemExit:
        raise
    except BaseException as exc:  # noqa: BLE001
        if is_oom(exc):
            if monitor.run_dir is not None:
                monitor.metrics["status"] = "oom"
                monitor.save_metrics()
            suggestion = max(1, config.batch_size // 2)
            emit("oom", message="Mémoire GPU insuffisante (CUDA Out of Memory).",
                 batch_size=config.batch_size, suggested_batch_size=suggestion,
                 run_dir=str(monitor.run_dir) if monitor.run_dir else None)
            if device == "cuda":
                torch.cuda.empty_cache()
            sys.exit(3)
        if monitor.run_dir is not None:
            monitor.metrics["status"] = "error"
            monitor.save_metrics()
        emit("error", message=f"{exc.__class__.__name__} : {exc}", traceback=traceback.format_exc())
        sys.exit(1)

    monitor.metrics["status"] = "finished"
    monitor.metrics["last_checkpoint"] = monitor._latest_checkpoint()
    monitor.save_metrics()
    emit("finished", run_dir=str(monitor.run_dir), checkpoint=monitor.metrics["last_checkpoint"])


if __name__ == "__main__":
    main()

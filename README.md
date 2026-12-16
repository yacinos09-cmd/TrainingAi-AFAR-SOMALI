# LocalVoiceStudio — IA vocale Afar & Somali (Windows / macOS)

Application de bureau **100 % hors ligne** pour :

1. **Préparer des données** audio + texte en **afar** (Qafar af) et en **somalien** (Af-Soomaali) : import, nettoyage, découpage automatique sur les silences (Silero VAD), studio d'alignement texte ↔ audio.
2. **Entraîner ou affiner** sur votre machine un modèle de synthèse vocale **VITS** (Coqui TTS) — GPU NVIDIA **CUDA** sous Windows, **Apple MPS** sur Mac M1-M4, ou CPU.
3. **Produire des voix off** prêtes pour l'audiovisuel : **WAV 48 kHz / 24 bits**, **MP3** et sous-titres **SRT** synchronisés, avec dictionnaire phonétique, réglage de vitesse, de pauses et d'expressivité, plus une **API REST** pour les autres PC du réseau.

---

## Architecture

L'interface est compilée seule (≈ 150-300 Mo). Le moteur IA (plusieurs Go) reste à côté, dans un environnement Python séparé : l'exécutable reste léger et stable, et le moteur peut être mis à jour sans recompiler.

```
LocalVoiceStudio/                ← dossier livré (ou dossier contenant LocalVoiceStudio.app)
├── LocalVoiceStudio.exe         interface PySide6 + SQLite (PyInstaller --onedir)
├── _internal/                   bibliothèques Qt de l'interface
├── engine/                      moteur IA, exécuté par runtime_cuda
│   ├── common.py                protocole d'événements @@EVENT, FFmpeg, choix CUDA/MPS/CPU
│   ├── textproc.py              normalisation afar/somali, nombres en lettres, découpage (stdlib)
│   ├── sysinfo.py               détection GPU / VRAM / CUDA / FFmpeg
│   ├── audio_processor.py       conversion FFmpeg, loudnorm, Silero VAD, segments 3-15 s
│   ├── train_tts.py             entraînement VITS : checkpoints, metrics.json, pause/reprise, OOM
│   ├── tts_backend.py           chargement d'un modèle + synthèse d'une phrase
│   ├── infer_tts.py             voix off : cache par phrase, export WAV 48k/24 bits + MP3 + SRT
│   └── server.py                API REST FastAPI (0.0.0.0:8080)
├── config/
│   ├── languages/afar.json      alphabet, nombres, abréviations… (modifiable sans recompiler)
│   ├── languages/somali.json
│   └── presets.json             préréglages selon la VRAM (8 / 12 / 16 / 24 Go+)
├── runtime_cuda/                Python 3.11 + PyTorch + Coqui TTS (créé par le script d'installation)
├── tools/ffmpeg/bin/            FFmpeg (Windows, téléchargé par le script)
├── datasets/  models/  exports/  data/localvoice.db  logs/
└── scripts/                     setup_cuda_env.bat, setup_env_mac.sh
```

Code source du dépôt :

```
src/main.py                      point d'entrée
src/localvoice/
├── paths.py  settings.py        dossiers (mode source, .exe, .app) et réglages
├── database.py                  schéma SQLite (locuteurs, segments, datasets, runs, dictionnaire)
├── runtime.py                   lancement des scripts du moteur via QProcess (non bloquant)
├── text_import.py               lecture .txt .csv .jsonl .docx .pdf
├── dataset_export.py            metadata.csv (format LJSpeech) + wavs/
└── ui/                          4 onglets : tableau de bord, données, entraînement, studio
LocalVoiceStudio.spec            configuration PyInstaller (Windows et macOS)
scripts/build_exe.bat            compilation Windows
scripts/build_mac.sh             compilation macOS
.github/workflows/build.yml      compilation automatique sur GitHub (Actions)
```

---

## Installation

### Option A — télécharger une version compilée (le plus simple)

1. Onglet **Actions** du dépôt → workflow **« Compilation Windows & macOS »** → **Run workflow**.
2. À la fin, téléchargez l'artefact `LocalVoiceStudio-Windows` ou `LocalVoiceStudio-macOS-AppleSilicon` et décompressez-le.
3. Installez le moteur IA (étape suivante).

### Installer le moteur IA

**Windows (GPU NVIDIA recommandé, pilote récent) :**

```bat
scripts\setup_cuda_env.bat          :: PyTorch 2.8 + CUDA 12.8 (RTX 20xx à 50xx)
scripts\setup_cuda_env.bat cu126    :: autre build CUDA si besoin
scripts\setup_cuda_env.bat cpu      :: sans GPU NVIDIA
```

Le script installe `uv`, Python 3.11, PyTorch, Coqui TTS, Silero VAD, FastAPI, puis télécharge FFmpeg dans `tools\ffmpeg\bin`. Comptez 5 à 6 Go et 10 à 30 minutes.

**macOS :**

```bash
bash scripts/setup_env_mac.sh       # Apple Silicon : MPS ; Mac Intel : CPU (PyTorch 2.2.2)
```

FFmpeg est installé via Homebrew s'il est présent. L'application n'est pas signée : au premier lancement, faites clic droit → **Ouvrir**, ou `xattr -dr com.apple.quarantine LocalVoiceStudio.app`.

### Option B — compiler vous-même

```bat
:: Windows
scripts\build_exe.bat               → dist\LocalVoiceStudio\LocalVoiceStudio.exe
```

```bash
# macOS
bash scripts/build_mac.sh           # → dist/LocalVoiceStudio-macOS/LocalVoiceStudio.app
```

### Option C — lancer depuis les sources (développement)

```bash
pip install -r requirements-ui.txt
python src/main.py
```

---

## Utilisation pas à pas

1. **Tableau de bord** — vérifiez le GPU, la VRAM, CUDA et FFmpeg ; créez un profil **locuteur** par langue (ex. `somali / amina`).
2. **Préparation des données**
   - *Textes* : importez vos textes ; ils sont nettoyés, normalisés (nombres en lettres, sigles, apostrophes) et découpés en phrases de 3 à 15 s. Un champ permet de tester la normalisation.
   - *Audio* : importez des fichiers (.wav .mp3 .m4a .flac…) ou enregistrez au micro. Conversion en WAV mono 16 bits 22 050/24 000 Hz, normalisation EBU R128, découpage Silero VAD.
   - *Studio d'alignement* : écoutez chaque segment (**F5**), corrigez le texte exact, **Ctrl+Entrée** pour valider et passer au suivant, **Ctrl+R** pour rejeter. « Attribuer les phrases importées » pré-remplit les transcriptions quand l'audio est la lecture d'un texte importé.
   - *Export* : produit `datasets/<langue>_<locuteur>_<date>/metadata.csv` + `wavs/`.
3. **Entraînement IA** — choisissez le dataset, « depuis zéro » ou « affiner un checkpoint », un préréglage VRAM, puis **Démarrer**. Courbes de perte en direct, échantillon audio à chaque checkpoint, **Pause** (sauvegarde puis arrêt), **Reprendre depuis checkpoint**, **Arrêter**. En cas de `CUDA Out of Memory`, l'application propose de diviser le batch par deux et de relancer.
4. **Studio voix off** — choisissez la voix, collez le script (ligne vide = paragraphe, `[pause:800]` = pause de 800 ms), découpez, pré-écoutez, régénérez une phrase, puis exportez WAV + MP3 + SRT. Le **dictionnaire phonétique** corrige la lecture des mots difficiles (`UNICEF → yuunisef`, `WhatsApp → watsab`…).
5. **Exporter un pack pour l'agent** — le bouton du Studio voix off crée un fichier `.lvspack` (voix + règles de langue + dictionnaire) à importer dans l'application [Agent vocal](https://github.com/yacinos09-cmd/Agent-AFAR-SOMALI), qui répond aux clients en afar et en somali.

### Quantité de données conseillée

| Audio validé (un seul locuteur, micro propre) | Résultat attendu |
|---|---|
| < 30 min | voix peu intelligible depuis zéro → affinez plutôt un modèle existant |
| 1 à 3 h | voix correcte, quelques erreurs |
| 5 à 10 h+ | qualité « production » |

Astuce : l'afar et le somalien sont deux langues couchitiques proches à l'écrit. Une fois une voix somalienne entraînée, l'affiner sur l'afar (« Affiner un checkpoint existant ») demande beaucoup moins de données qu'un entraînement depuis zéro.

Durée : sur une RTX 3060 12 Go, comptez plusieurs heures à une ou deux journées selon le volume. Sur Mac (MPS) ou CPU, l'entraînement est nettement plus lent ; ces plateformes conviennent surtout à la préparation des données et à la génération des voix off.

---

## API REST (mode serveur réseau)

Onglet **Studio voix off → Serveur réseau local → Démarrer**. Documentation interactive : `http://IP_DU_PC:8080/docs`.

```bash
curl http://192.168.1.20:8080/models
curl -X POST http://192.168.1.20:8080/synthesize -H "Content-Type: application/json" \
     -d '{"model": "somali/amina/vits_somali_amina-…", "text": "Nabad gelyo.", "format": "mp3", "speed": 1.0}' \
     -o voix.mp3
curl -X POST http://192.168.1.20:8080/subtitles -H "Content-Type: application/json" \
     -d '{"model": "somali/amina/vits_somali_amina-…", "text": "Nabad gelyo."}' -o voix.srt
```

Sous Windows, autorisez le port 8080 dans le pare-feu.

---

## Choix techniques

- **VITS (Coqui TTS, fork maintenu `coqui-tts` 0.28)** : modèle de bout en bout qui lit directement les caractères. Il ne demande ni phonémiseur ni vocodeur séparé, ce qui convient aux langues peu dotées à alphabet latin. XTTS-v2 et F5-TTS n'ont pas de tokeniseur afar/somali et leurs licences sont restrictives pour un usage commercial.
- **PyTorch 2.8** : à partir de la 2.9, torchaudio exige `torchcodec` et les DLL FFmpeg partagées, une source fréquente de pannes sous Windows.
- **Accumulation de gradient** : VITS entraîne générateur et discriminateur avec deux optimiseurs, et Coqui Trainer refuse l'accumulation dans ce cas. Elle est donc fixée à 1 ; ce sont les préréglages de batch qui s'adaptent à la VRAM.
- **Communication interface ↔ moteur** : lignes `@@EVENT {json}` sur la sortie standard, `metrics.json` dans chaque run, et fichier drapeau `STOP` pour la pause.

## Points à valider par des locuteurs natifs

Les règles de `config/languages/*.json` (noms des nombres, mots de liaison *iyo* / *kee*, ordre unités/dizaines, abréviations) sont **des valeurs de départ**, surtout pour l'afar. Corrigez-les dans ces fichiers JSON : elles sont relues à chaque lancement, sans recompilation.

## Base de données (SQLite `data/localvoice.db`)

`speakers` · `text_sources` · `sentences` · `audio_sources` · `segments` (transcription + statut `en_attente` / `validé` / `rejeté`) · `datasets` · `training_runs` · `phonetic_dict`. Le schéma complet est dans `src/localvoice/database.py`.

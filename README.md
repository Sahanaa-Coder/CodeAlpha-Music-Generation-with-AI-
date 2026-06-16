# 🎵 MelodAI — AI Music Generation System

> **Neural music composition powered by LSTM deep learning.**
> Build for the CodeAlpha Python Programming & AI Internship.

---

## Table of Contents
1. [Overview](#overview)
2. [Architecture](#architecture)
3. [Features](#features)
4. [Project Structure](#project-structure)
5. [Installation](#installation)
6. [Running the App](#running-the-app)
7. [Training a Model](#training-a-model)
8. [API Reference](#api-reference)
9. [Deployment](#deployment)
10. [Tech Stack](#tech-stack)

---

## Overview

MelodAI is a full-stack AI music generation system. You configure a **genre**, **mood**, **length**, and **creativity temperature** — the backend generates a novel MIDI composition using a trained LSTM neural network (or a built-in rule-based engine when no model is available) and streams the result back to a polished web UI.

Key design decisions:
- **Zero dependency on pre-trained models** — works out of the box via rule-based fallback
- **Genre-isolated models** — each genre trains independently, no cross-contamination
- **Mood conditioning** — affects BPM, pitch range, and temperature bias
- **Temperature sampling** — prevents repetitive output; higher = more experimental

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                     Web Browser                         │
│  ┌──────────┐  ┌───────────┐  ┌──────────────────────┐ │
│  │  Studio  │  │  History  │  │     Train Panel      │ │
│  │  Panel   │  │  Panel    │  │ (upload + train UI)  │ │
│  └────┬─────┘  └─────┬─────┘  └──────────┬───────────┘ │
└───────┼──────────────┼───────────────────┼─────────────┘
        │  REST API    │                   │
        ▼              ▼                   ▼
┌───────────────────────────────────────────────────────┐
│                 Flask Application (app.py)            │
│  /api/generate  /api/history  /api/train  /api/status │
└──────────────────────────┬────────────────────────────┘
                           │
          ┌────────────────┼────────────────┐
          ▼                ▼                ▼
  ┌───────────────┐ ┌────────────┐ ┌──────────────┐
  │MusicGenerator │ │MIDIConverter│ │  Model Store │
  │  (LSTM/rules) │ │(music21/pm) │ │ models/<genre>│
  └───────┬───────┘ └─────┬──────┘ └──────────────┘
          │               │
          ▼               ▼
  ┌──────────────┐ ┌─────────────────┐
  │  TensorFlow  │ │  music21 /      │
  │  Keras LSTM  │ │  pretty_midi    │
  └──────────────┘ └─────────────────┘
```

### LSTM Model Architecture

```
Input: (batch, SEQ_LEN=40)  ← Integer note indices
    │
    ▼
Embedding(vocab_sz → 128)
    │
    ▼
Bidirectional LSTM(512, return_sequences=True) + BatchNorm + Dropout(0.3)
    │
    ▼
LSTM(256, return_sequences=True) + BatchNorm + Dropout(0.3)
    │
    ▼
LSTM(128) + BatchNorm + Dropout(0.3)
    │
    ▼
Dense(256, relu) + Dropout(0.4)
    │
    ▼
Dense(128, relu) + Dropout(0.3)
    │
    ▼
Dense(vocab_sz, softmax)  ← Probability over next note
```

---

## Features

| Feature | Status |
|---------|--------|
| 5 Genres (Classical, Jazz, Piano, Lo-Fi, Electronic) | ✅ |
| 5 Moods with BPM & pitch bias | ✅ |
| Length control (50–500 notes) | ✅ |
| Temperature-based sampling | ✅ |
| Multiple variations (1–5) | ✅ |
| Seed melody (text or MIDI upload) | ✅ |
| MIDI file download | ✅ |
| Generation history | ✅ |
| Dark / Light theme | ✅ |
| Rule-based fallback (no training needed) | ✅ |
| LSTM training via web UI | ✅ |
| CLI training script | ✅ |
| Model checkpointing + early stopping | ✅ |

---

## Project Structure

```
melodai/
├── app.py                 # Flask routes & application entry point
├── music_generator.py     # LSTM model, training, and inference
├── midi_utils.py          # MIDI ↔ note-string conversion
├── train.py               # CLI training script
├── requirements.txt
├── pyrightconfig.json     # Local environment mapping for static analyzers
├── README.md
│
├── templates/
│   └── index.html         # Single-page web application
│
├── static/
│   ├── css/style.css      # Full design system + dark/light themes
│   ├── js/main.js         # Front-end controller
│   ├── midi/              # Generated MIDI files (auto-created)
│   └── audio/             # Optional rendered audio
│
├── models/
│   ├── classical/
│   │   ├── model.keras    # Trained Keras model
│   │   └── vocab.json     # Note vocabulary mappings
│   ├── jazz/ …
│   └── …
│
├── data/
│   ├── uploads/           # User-uploaded MIDI files
│   └── processed/         # Pre-processed corpora (optional)
│
└── checkpoints/           # Best-epoch model snapshots
    └── classical_best.keras
```

---

## Installation

### Prerequisites
- Python 3.10+
- pip

### Steps

```bash
# 1. Clone / download the project
cd melodai

# 2. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# Note: On Python 3.12+ (including Python 3.14), setuptools v82.0.0+ removes the `pkg_resources` API.
# The requirements.txt file pins setuptools<82.0.0 to prevent ModuleNotFoundErrors during pretty_midi execution.

# 4. (Optional) Install MuseScore / LilyPond for music21 notation
#    macOS:   brew install lilypond
#    Ubuntu:  sudo apt-get install lilypond
#    Windows: download from lilypond.org
```

> **Minimal install** (no deep learning, rule-based only):
> ```bash
> pip install flask music21 pretty_midi numpy "setuptools<82.0.0"
> ```

---

## Running the App

```bash
python app.py
# → http://localhost:5000
```

The web UI works immediately in rule-based mode — no training needed.

---

## Training a Model

### Via Web UI
1. Open **Train** tab in the web interface
2. Upload MIDI files for your chosen genre (drag & drop supported)
3. Select the genre from the dropdown
4. Click **Start Training**
5. Progress logs appear in the UI; model saves automatically

### Via CLI

```bash
# Train a single genre
python train.py --genre classical --midi_dir data/midi/classical

# Train all genres at once
python train.py --all --midi_root data/midi

# Custom hyperparameters
python train.py --genre jazz --midi_dir data/midi/jazz \
    --epochs 100 --batch_size 64 --seq_len 50
```

### Where to get MIDI datasets
| Genre | Source |
|-------|--------|
| Classical | [Classical Archives](https://www.classicalarchives.com/midi.html) · [Mutopia](https://www.mutopiaproject.org/) |
| Jazz | [The Jazz Page](http://www.thejazzpage.de/index1E.html) |
| Piano | [Piano MIDI](http://www.piano-midi.de/) |
| Lo-Fi | Custom or extracted from YouTube MIDI packs |
| Electronic | [FreeMidi.org](https://freemidi.org/) |

---

## API Reference

| Endpoint | Method | Description |
|----------|--------|-------------|
| `GET  /` | GET | Web UI |
| `GET  /api/genres` | GET | Genre list with metadata |
| `POST /api/generate` | POST | Generate music |
| `GET  /api/history` | GET | Recent generations (max 20) |
| `POST /api/upload_midi` | POST | Upload MIDI as seed |
| `POST /api/train` | POST | Trigger training |
| `GET  /api/model_status` | GET | Which models are trained |
| `GET  /download/<file>` | GET | Download MIDI file |

### POST /api/generate

```json
{
  "genre":       "classical",
  "mood":        "calm",
  "length":      150,
  "temperature": 1.0,
  "variations":  2,
  "seed_notes":  "C4, E4, G4"
}
```

Response:
```json
{
  "success": true,
  "results": [
    {
      "id":          "a3f2b1c4",
      "variation":   1,
      "variations":  2,
      "genre":       "classical",
      "mood":        "calm",
      "notes":       150,
      "temperature": 1.0,
      "midi_url":    "/static/midi/melodai_a3f2b1c4.mid",
      "preview":     ["C4","E4","G4","A4","F4","G4","E4","D4","C4","B3"],
      "full_notes":  ["C4","E4","G4","A4","F4","G4","E4","D4","C4","B3","A4","F4","G4","E4","D4"]
    }
  ]
}
```

---

## Deployment

### Local (development)
```bash
python app.py
```

### Production (Gunicorn)
```bash
pip install gunicorn
gunicorn -w 2 -b 0.0.0.0:5000 app:app
```

### Docker
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
EXPOSE 5000
CMD ["gunicorn", "-w", "2", "-b", "0.0.0.0:5000", "app:app"]
```

```bash
docker build -t melodai .
docker run -p 5000:5000 melodai
```

### Render / Railway / Fly.io
These all accept a `Procfile`:
```
web: gunicorn app:app
```

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Deep Learning | TensorFlow 2.16 · Keras |
| Music Processing | music21 · pretty_midi |
| Backend | Flask 3.0 |
| Frontend | Vanilla JS · CSS3 · HTML5 |
| Fonts | Syne · DM Mono · Inter (Google Fonts) |

---

## License

MIT — free for personal and educational use.

---

*Built with ❤️ for the CodeAlpha AI/ML Internship Portfolio*

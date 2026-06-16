"""
MelodAI - AI Music Generation System
Flask Web Application Entry Point

Author: Sahanaa (CodeAlpha Internship)
Version: 1.0.0
"""

import os
import json
import uuid
import logging
from pathlib import Path
from flask import Flask, render_template, request, jsonify, send_file

from music_generator import MusicGenerator
from midi_utils import MIDIConverter

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("MelodAI")

# ── App Setup ─────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024   # 32 MB upload limit
app.config["UPLOAD_FOLDER"]      = Path("data/uploads")
app.config["OUTPUT_FOLDER"]      = Path("static/midi")
app.config["AUDIO_FOLDER"]       = Path("static/audio")

for folder in [app.config["UPLOAD_FOLDER"],
               app.config["OUTPUT_FOLDER"],
               app.config["AUDIO_FOLDER"]]:
    folder.mkdir(parents=True, exist_ok=True)

# ── Globals ───────────────────────────────────────────────────────────────────
generator  = MusicGenerator()
converter  = MIDIConverter()
history    = []          # In-memory generation history (latest 20)


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    """Serve the main web interface."""
    return render_template("index.html")


@app.route("/api/genres", methods=["GET"])
def get_genres():
    """Return available genres and their descriptions."""
    genres = {
        "classical": {
            "label": "Classical",
            "description": "Orchestral, structured compositions",
            "icon": "🎻",
            "color": "#8B5CF6"
        },
        "jazz": {
            "label": "Jazz",
            "description": "Improvisational, syncopated rhythms",
            "icon": "🎷",
            "color": "#F59E0B"
        },
        "piano": {
            "label": "Piano",
            "description": "Solo piano arrangements",
            "icon": "🎹",
            "color": "#3B82F6"
        },
        "lofi": {
            "label": "Lo-Fi",
            "description": "Relaxed, atmospheric beats",
            "icon": "🌙",
            "color": "#10B981"
        },
        "electronic": {
            "label": "Electronic",
            "description": "Synthesized, rhythmic patterns",
            "icon": "⚡",
            "color": "#EF4444"
        }
    }
    return jsonify(genres)


@app.route("/api/generate", methods=["POST"])
def generate_music():
    """
    Generate music based on user parameters.

    JSON body:
        genre       (str)   : One of classical/jazz/piano/lofi/electronic
        mood        (str)   : happy/sad/energetic/calm/mysterious
        length      (int)   : Number of notes to generate (50–500)
        temperature (float) : Sampling temperature 0.5–2.0
        variations  (int)   : Number of variations (1–5)
        seed_notes  (str)   : Optional comma-separated seed note string
    """
    try:
        data        = request.get_json(force=True)
        genre       = data.get("genre",       "classical")
        mood        = data.get("mood",        "calm")
        length      = int(data.get("length",  150))
        temperature = float(data.get("temperature", 1.0))
        variations  = int(data.get("variations",  1))
        seed_notes  = data.get("seed_notes",  None)

        # Clamp ranges
        length      = max(50, min(500, length))
        temperature = max(0.5, min(2.0, temperature))
        variations  = max(1,  min(5,   variations))

        logger.info(f"Generating {variations}×{length} notes | genre={genre} mood={mood} temp={temperature}")

        results = []
        for v in range(variations):
            gen_id    = str(uuid.uuid4())[:8]
            midi_path = app.config["OUTPUT_FOLDER"] / f"melodai_{gen_id}.mid"

            # Generate note sequence
            notes = generator.generate(
                genre=genre,
                mood=mood,
                length=length,
                temperature=temperature,
                seed_notes=seed_notes
            )

            # Write MIDI file
            converter.notes_to_midi(notes, str(midi_path), genre=genre, mood=mood)

            result = {
                "id":         gen_id,
                "variation":  v + 1,
                "variations": variations,
                "genre":      genre,
                "mood":       mood,
                "notes":      len(notes),
                "temperature":temperature,
                "midi_url":   f"/static/midi/melodai_{gen_id}.mid",
                "preview":    notes[:10],      # First 10 notes for display
                "full_notes": notes            # Full sequence for in-browser playback
            }
            results.append(result)

            # Keep history (newest first, max 20)
            history.insert(0, {
                **result,
                "label": f"{genre.title()} · {mood.title()} · {length} notes"
            })

        # Trim history
        while len(history) > 20:
            history.pop()

        return jsonify({"success": True, "results": results})

    except Exception as e:
        logger.exception("Generation failed")
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/history", methods=["GET"])
def get_history():
    """Return recent generation history."""
    return jsonify(history[:20])


@app.route("/api/upload_midi", methods=["POST"])
def upload_midi():
    """
    Accept a user-uploaded MIDI file, extract notes, and return as seed.
    """
    try:
        if "file" not in request.files:
            return jsonify({"success": False, "error": "No file uploaded"}), 400

        f         = request.files["file"]
        save_path = app.config["UPLOAD_FOLDER"] / f.filename
        f.save(str(save_path))

        notes = converter.midi_to_notes(str(save_path))
        seed  = ",".join(notes[:40])   # Use first 40 notes as seed

        return jsonify({"success": True, "seed_notes": seed, "total_notes": len(notes)})

    except Exception as e:
        logger.exception("MIDI upload failed")
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/train", methods=["POST"])
def train_model():
    """
    Trigger model training on uploaded MIDI files for a genre.

    JSON body:
        genre (str): Genre to train
    """
    try:
        data  = request.get_json(force=True)
        genre = data.get("genre", "classical")

        midi_dir = app.config["UPLOAD_FOLDER"]
        midi_files = list(midi_dir.glob("*.mid")) + list(midi_dir.glob("*.midi"))

        if not midi_files:
            return jsonify({"success": False, "error": "No MIDI files found in uploads/"}), 400

        logger.info(f"Starting training for genre={genre} with {len(midi_files)} files")

        # Train (runs synchronously; for large datasets use a background task queue)
        metrics = generator.train(genre=genre, midi_files=[str(p) for p in midi_files])

        return jsonify({"success": True, "genre": genre, "metrics": metrics})

    except Exception as e:
        logger.exception("Training failed")
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/model_status", methods=["GET"])
def model_status():
    """Return which genre models are available."""
    status = generator.get_model_status()
    return jsonify(status)


@app.route("/download/<filename>")
def download_midi(filename):
    """Serve a generated MIDI file for download."""
    path = app.config["OUTPUT_FOLDER"] / filename
    if not path.exists():
        return jsonify({"error": "File not found"}), 404
    return send_file(str(path), as_attachment=True, download_name=filename)


# ── Entry Point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logger.info("🎵  MelodAI starting on http://localhost:5000")
    app.run(debug=True, host="0.0.0.0", port=5000)

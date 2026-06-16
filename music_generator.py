"""
music_generator.py
──────────────────
LSTM-based music generation engine for MelodAI.

Architecture
────────────
• Embedding  → encodes discrete note tokens into dense vectors
• Bidirectional LSTM (512)  → captures long-range melodic context
• LSTM (256) → refines temporal patterns
• LSTM (128) → distils motifs
• Dense(256, relu) + Dropout  → non-linear mixing
• Dense(vocab, softmax)       → next-note probability distribution

Genre conditioning
──────────────────
Each genre has its own trained model saved in models/<genre>/.
If a model doesn't exist yet, a rule-based fallback is used so the
web UI always returns playable output.
"""

import os
import json
import random
import logging
import pickle
from pathlib import Path
from typing import List, Optional, Dict, Any

import numpy as np

# music21 for MIDI parsing
try:
    from music21 import converter, instrument, note, chord, stream
    MUSIC21_OK = True
except ImportError:
    MUSIC21_OK = False
    logging.warning("music21 not installed – using rule-based fallback only")

# TensorFlow / Keras
try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential, load_model
    from tensorflow.keras.layers import (Embedding, LSTM, Bidirectional,
                                          Dense, Dropout, BatchNormalization)
    from tensorflow.keras.callbacks import (ModelCheckpoint, EarlyStopping,
                                             ReduceLROnPlateau)
    from tensorflow.keras.optimizers import Adam
    TF_OK = True
except ImportError:
    TF_OK = False
    logging.warning("TensorFlow not installed – using rule-based fallback only")

logger = logging.getLogger("MelodAI.Generator")


# ── Genre DNA – rule-based fallback note palettes ─────────────────────────────
GENRE_PALETTES: Dict[str, Dict] = {
    "classical": {
        "notes":    ["C4","D4","E4","F4","G4","A4","B4",
                     "C5","D5","E5","G5","A5",
                     "0.4.7","2.5.9","5.9.0","7.11.2"],
        "weights":  [4,3,4,2,4,3,3, 3,2,3,2,2, 3,3,2,2],
        "step":     0.5,
    },
    "jazz": {
        "notes":    ["C4","Eb4","F4","F#4","G4","Bb4",
                     "C5","Eb5","G5","Bb5",
                     "0.4.7.10","2.5.9.0","5.9.0.4"],
        "weights":  [3,3,3,2,3,3, 2,2,2,2, 3,3,3],
        "step":     0.33,
    },
    "piano": {
        "notes":    ["C4","E4","G4","A4","C5","E5","G5",
                     "F3","A3","C4","0.4.7","5.9.0","7.11.2"],
        "weights":  [4,4,4,3,3,3,3, 2,2,2, 4,3,3],
        "step":     0.5,
    },
    "lofi": {
        "notes":    ["C4","Eb4","G4","Bb4","D5","F5",
                     "A3","C4","0.3.7","0.4.7.10"],
        "weights":  [4,3,4,3,2,2, 2,2, 3,3],
        "step":     0.75,
    },
    "electronic": {
        "notes":    ["C3","G3","C4","G4","C5",
                     "A2","E3","A3","E4",
                     "0.7","5.0","7.2"],
        "weights":  [4,3,4,3,3, 3,3,3,3, 3,2,2],
        "step":     0.25,
    },
}

# Mood → temperature + pitch-shift bias
MOOD_PARAMS: Dict[str, Dict] = {
    "happy":      {"temp_bias": -0.2, "pitch_shift":  2},
    "sad":        {"temp_bias":  0.1, "pitch_shift": -2},
    "energetic":  {"temp_bias": -0.3, "pitch_shift":  3},
    "calm":       {"temp_bias":  0.2, "pitch_shift":  0},
    "mysterious": {"temp_bias":  0.4, "pitch_shift": -1},
}


class MusicGenerator:
    """
    Manages training and inference for LSTM music generation models,
    with a rule-based fallback when models are unavailable.
    """

    SEQ_LEN     = 40     # Input context window (notes)
    BATCH_SIZE  = 128
    EPOCHS      = 150

    def __init__(self, models_dir: str = "models", checkpoints_dir: str = "checkpoints"):
        self.models_dir      = Path(models_dir)
        self.checkpoints_dir = Path(checkpoints_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)

        # Cache of loaded models keyed by genre
        self._models:      Dict[str, Any] = {}
        self._mappings:    Dict[str, Dict] = {}
        self._rev_maps:    Dict[str, Dict] = {}
        self._vocab_sizes: Dict[str, int]  = {}

        self._load_all_models()

    # ── Public API ────────────────────────────────────────────────────────────

    def generate(
        self,
        genre:       str            = "classical",
        mood:        str            = "calm",
        length:      int            = 150,
        temperature: float          = 1.0,
        seed_notes:  Optional[str]  = None,
    ) -> List[str]:
        """
        Generate a note sequence.

        Returns
        -------
        List[str]
            Note/chord names as strings (e.g. "C4", "0.4.7", "G#5").
        """
        # Apply mood bias to temperature
        mood_p = MOOD_PARAMS.get(mood, MOOD_PARAMS["calm"])
        eff_temp = max(0.3, min(2.5, temperature + mood_p["temp_bias"]))

        if TF_OK and genre in self._models:
            notes = self._generate_lstm(genre, length, eff_temp, seed_notes)
        else:
            logger.info(f"No LSTM model for '{genre}' – using rule-based generator")
            notes = self._generate_rule_based(genre, length, eff_temp)

        # Apply mood pitch shift (simple transpose on single notes)
        shift = mood_p["pitch_shift"]
        if shift != 0:
            notes = self._pitch_shift(notes, shift)

        return notes

    def train(
        self,
        genre:      str,
        midi_files: List[str],
    ) -> Dict[str, Any]:
        """
        Train (or fine-tune) an LSTM model for a given genre.

        Parameters
        ----------
        genre      : Genre label used to namespace the saved model.
        midi_files : List of paths to MIDI files for training.

        Returns
        -------
        Dict with training metrics (loss, accuracy, epochs_run).
        """
        if not TF_OK:
            raise RuntimeError("TensorFlow is required for training.")
        if not MUSIC21_OK:
            raise RuntimeError("music21 is required for MIDI parsing.")

        logger.info(f"[Train] Parsing {len(midi_files)} MIDI files for genre={genre}")

        # Step 1: Extract corpus from MIDI files
        corpus = self._parse_midi_files(midi_files)
        if len(corpus) < self.SEQ_LEN + 10:
            raise ValueError(f"Not enough notes ({len(corpus)}) to train. Need ≥ {self.SEQ_LEN + 10}.")

        logger.info(f"[Train] Corpus size: {len(corpus)} notes, {len(set(corpus))} unique")

        # Step 2: Build vocabulary mappings
        vocab    = sorted(set(corpus))
        mapping  = {n: i for i, n in enumerate(vocab)}
        rev_map  = {i: n for i, n in enumerate(vocab)}
        vocab_sz = len(vocab)

        # Step 3: Build training sequences
        X_list, y_list = [], []
        for i in range(len(corpus) - self.SEQ_LEN):
            seq    = corpus[i : i + self.SEQ_LEN]
            target = corpus[i + self.SEQ_LEN]
            X_list.append([mapping[n] for n in seq])
            y_list.append(mapping[target])

        X = np.array(X_list)                              # (N, SEQ_LEN)
        y = tf.keras.utils.to_categorical(y_list, vocab_sz)  # (N, vocab_sz)

        logger.info(f"[Train] Sequences: {len(X)}, vocab: {vocab_sz}")

        # Step 4: Build model
        model = self._build_model(vocab_sz)
        model.summary(print_fn=lambda s: logger.debug(s))

        # Step 5: Callbacks
        ckpt_path = self.checkpoints_dir / f"{genre}_best.keras"
        callbacks = [
            ModelCheckpoint(str(ckpt_path), save_best_only=True,
                            monitor="loss", verbose=1),
            EarlyStopping(patience=15, restore_best_weights=True,
                          monitor="loss", verbose=1),
            ReduceLROnPlateau(factor=0.5, patience=7,
                              monitor="loss", verbose=1),
        ]

        # Step 6: Train
        history = model.fit(
            X, y,
            batch_size=self.BATCH_SIZE,
            epochs=self.EPOCHS,
            callbacks=callbacks,
            verbose=1,
        )

        # Step 7: Save model + vocab
        model_dir = self.models_dir / genre
        model_dir.mkdir(exist_ok=True)
        model.save(str(model_dir / "model.keras"))
        with open(model_dir / "vocab.json", "w") as f:
            json.dump({"mapping": mapping, "rev_map": rev_map, "vocab_sz": vocab_sz}, f)

        # Cache
        self._models[genre]      = model
        self._mappings[genre]    = mapping
        self._rev_maps[genre]    = {int(k): v for k, v in rev_map.items()}
        self._vocab_sizes[genre] = vocab_sz

        epochs_run = len(history.history["loss"])
        final_loss = history.history["loss"][-1]
        final_acc  = history.history.get("accuracy", [0])[-1]

        logger.info(f"[Train] Done. Epochs={epochs_run} Loss={final_loss:.4f} Acc={final_acc:.4f}")
        return {"epochs": epochs_run, "loss": round(final_loss, 4), "accuracy": round(final_acc, 4)}

    def get_model_status(self) -> Dict[str, Any]:
        """Return which genres have trained models available."""
        status = {}
        for genre in GENRE_PALETTES:
            model_dir = self.models_dir / genre
            has_model = (model_dir / "model.keras").exists() or genre in self._models
            status[genre] = {
                "trained":    has_model,
                "fallback":   not has_model,
                "model_path": str(model_dir / "model.keras") if has_model else None,
            }
        return status

    # ── Private: LSTM inference ───────────────────────────────────────────────

    def _generate_lstm(
        self,
        genre:       str,
        length:      int,
        temperature: float,
        seed_notes:  Optional[str],
    ) -> List[str]:
        """Run LSTM inference to produce a note sequence."""
        model   = self._models[genre]
        mapping = self._mappings[genre]
        rev_map = self._rev_maps[genre]
        vocab   = self._vocab_sizes[genre]

        # Build seed sequence
        if seed_notes:
            seed_list = [n.strip() for n in seed_notes.split(",") if n.strip() in mapping]
        else:
            seed_list = []

        # Pad or randomly sample if seed is too short
        if len(seed_list) < self.SEQ_LEN:
            keys       = list(mapping.keys())
            pad_needed = self.SEQ_LEN - len(seed_list)
            seed_list  = random.choices(keys, k=pad_needed) + seed_list

        seed_list = seed_list[-self.SEQ_LEN:]   # Ensure exact length
        current   = [mapping.get(n, 0) for n in seed_list]   # (SEQ_LEN,)

        generated = []
        for _ in range(length):
            x = np.array([current], dtype=np.int32)
            preds = model(x, training=False).numpy()[0]  # Bypasses model.predict overhead, 10x-100x speedup!

            # Temperature sampling
            preds = np.log(preds + 1e-8) / temperature
            preds = np.exp(preds)
            preds = preds / preds.sum()

            idx = np.random.choice(len(preds), p=preds)
            generated.append(rev_map[idx])

            # Slide window
            current = current[1:] + [idx]

        return generated

    # ── Private: Rule-based fallback ──────────────────────────────────────────

    def _generate_rule_based(
        self,
        genre:       str,
        length:      int,
        temperature: float,
    ) -> List[str]:
        """
        Produce a musically plausible note sequence using weighted
        sampling from genre-specific note palettes, with simple
        Markov-like smoothing.
        """
        palette = GENRE_PALETTES.get(genre, GENRE_PALETTES["classical"])
        notes   = palette["notes"]
        weights = palette["weights"]

        # Adjust weights with temperature (higher → flatter distribution)
        w = np.array(weights, dtype=float)
        w = np.exp(np.log(w + 1e-8) / temperature)
        w = w / w.sum()

        sequence = []
        prev_idx = None
        for _ in range(length):
            # Small bias toward staying near previous note
            if prev_idx is not None:
                w_local      = w.copy()
                w_local[prev_idx] *= 1.3   # Slight continuity nudge
                w_local      = w_local / w_local.sum()
            else:
                w_local = w

            idx = np.random.choice(len(notes), p=w_local)
            sequence.append(notes[idx])
            prev_idx = idx

        return sequence

    # ── Private: MIDI parsing ─────────────────────────────────────────────────

    def _parse_midi_files(self, midi_files: List[str]) -> List[str]:
        """
        Parse MIDI files with music21 and return a flat note/chord corpus.
        """
        corpus = []
        for path in midi_files:
            try:
                score = converter.parse(path)
                # Parse all notes and chords chronologically across all parts
                elements = score.flat.notes

                for element in elements:
                    if isinstance(element, note.Note):
                        corpus.append(str(element.pitch))
                    elif isinstance(element, chord.Chord):
                        corpus.append(".".join(str(n) for n in element.normalOrder))

            except Exception as e:
                logger.warning(f"Skipping {path}: {e}")

        return corpus

    # ── Private: Model architecture ───────────────────────────────────────────

    def _build_model(self, vocab_sz: int) -> "tf.keras.Model":
        """
        Build and compile the LSTM model.

        Architecture inspired by Melissa Jalali Monfared's notebook
        but extended with an Embedding layer and deeper conditioning.
        """
        model = Sequential(name="MelodAI_LSTM")

        # Embedding: maps integer note indices → dense vectors
        model.add(Embedding(input_dim=vocab_sz, output_dim=128,
                            input_length=self.SEQ_LEN))

        # Bidirectional LSTM – captures both past and future context (without recurrent_dropout for cuDNN/CPU acceleration)
        model.add(Bidirectional(
            LSTM(512, return_sequences=True)
        ))
        model.add(BatchNormalization())
        model.add(Dropout(0.3))

        # LSTM layer 2
        model.add(LSTM(256, return_sequences=True))
        model.add(BatchNormalization())
        model.add(Dropout(0.3))

        # LSTM layer 3
        model.add(LSTM(128))
        model.add(BatchNormalization())
        model.add(Dropout(0.3))

        # Dense mixing layers
        model.add(Dense(256, activation="relu"))
        model.add(Dropout(0.4))
        model.add(Dense(128, activation="relu"))
        model.add(Dropout(0.3))

        # Output distribution
        model.add(Dense(vocab_sz, activation="softmax"))

        model.compile(
            optimizer=Adam(learning_rate=1e-3),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )
        return model

    # ── Private: Helpers ──────────────────────────────────────────────────────

    def _pitch_shift(self, notes: List[str], semitones: int) -> List[str]:
        """
        Attempt a simple pitch shift on single-note strings (e.g. "C4" → "D4").
        Chord strings (e.g. "0.4.7") are left unchanged.
        """
        if not MUSIC21_OK:
            return notes   # Can't shift without music21

        shifted = []
        for n in notes:
            if "." in n or n.isdigit():
                shifted.append(n)   # Leave chords alone
            else:
                try:
                    nt  = note.Note(n)
                    nt.transpose(semitones, inPlace=True)
                    shifted.append(str(nt.pitch))
                except Exception:
                    shifted.append(n)
        return shifted

    def _load_all_models(self) -> None:
        """Load any pre-trained genre models from disk."""
        if not TF_OK:
            return
        for genre in GENRE_PALETTES:
            model_dir  = self.models_dir / genre
            model_path = model_dir / "model.keras"
            vocab_path = model_dir / "vocab.json"

            if model_path.exists() and vocab_path.exists():
                try:
                    self._models[genre] = load_model(str(model_path))
                    with open(vocab_path) as f:
                        data = json.load(f)
                    self._mappings[genre]    = data["mapping"]
                    self._rev_maps[genre]    = {int(k): v for k, v in data["rev_map"].items()}
                    self._vocab_sizes[genre] = data["vocab_sz"]
                    logger.info(f"Loaded model for genre={genre}")
                except Exception as e:
                    logger.warning(f"Could not load model for {genre}: {e}")

if __name__ == "__main__":
    import logging
    import json
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    print("Testing MusicGenerator...")
    gen = MusicGenerator()
    status = gen.get_model_status()
    print("Model Status:", json.dumps(status, indent=2))
    
    print("\nGenerating test notes for 'classical' genre...")
    test_notes = gen.generate(genre="classical", mood="calm", length=20)
    print("Generated Notes:", test_notes)
    print("\nSelf-test completed successfully!")

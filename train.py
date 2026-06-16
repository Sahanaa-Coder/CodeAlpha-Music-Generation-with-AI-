"""
train.py
────────
CLI training script for MelodAI genre models.

Usage
─────
  python train.py --genre classical --midi_dir data/midi/classical
  python train.py --genre jazz      --midi_dir data/midi/jazz --epochs 100
  python train.py --all             --midi_root data/midi

Arguments
─────────
  --genre       Genre to train (classical/jazz/piano/lofi/electronic)
  --midi_dir    Directory containing .mid files for the specified genre
  --midi_root   Root directory with genre sub-folders (used with --all)
  --epochs      Max training epochs (default: 150)
  --batch_size  Training batch size (default: 128)
  --seq_len     Input sequence length in notes (default: 40)
  --all         Train all genres found under --midi_root
"""

import argparse
import logging
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("training.log"),
    ]
)
logger = logging.getLogger("MelodAI.Train")


def train_genre(genre: str, midi_dir: str, epochs: int, batch_size: int, seq_len: int):
    """Train a single genre model."""
    from music_generator import MusicGenerator

    midi_files = (
        list(Path(midi_dir).glob("*.mid")) +
        list(Path(midi_dir).glob("*.midi"))
    )

    if not midi_files:
        logger.error(f"No MIDI files found in {midi_dir}")
        return

    logger.info(f"Training genre='{genre}' with {len(midi_files)} files")

    gen = MusicGenerator()
    gen.SEQ_LEN    = seq_len
    gen.EPOCHS     = epochs
    gen.BATCH_SIZE = batch_size

    metrics = gen.train(genre=genre, midi_files=[str(p) for p in midi_files])
    logger.info(f"Training complete: {metrics}")


def main():
    parser = argparse.ArgumentParser(description="Train MelodAI genre models")
    parser.add_argument("--genre",      type=str, default="classical")
    parser.add_argument("--midi_dir",   type=str, default=None)
    parser.add_argument("--midi_root",  type=str, default="data/midi")
    parser.add_argument("--epochs",     type=int, default=150)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--seq_len",    type=int, default=40)
    parser.add_argument("--all",        action="store_true")
    args = parser.parse_args()

    GENRES = ["classical", "jazz", "piano", "lofi", "electronic"]

    if args.all:
        root = Path(args.midi_root)
        for genre in GENRES:
            genre_dir = root / genre
            if genre_dir.exists():
                train_genre(genre, str(genre_dir), args.epochs, args.batch_size, args.seq_len)
            else:
                logger.warning(f"Skipping genre '{genre}' – directory not found: {genre_dir}")
    else:
        midi_dir = args.midi_dir or f"data/midi/{args.genre}"
        train_genre(args.genre, midi_dir, args.epochs, args.batch_size, args.seq_len)


if __name__ == "__main__":
    main()

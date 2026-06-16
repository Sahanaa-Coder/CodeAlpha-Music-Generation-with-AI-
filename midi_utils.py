"""
midi_utils.py
─────────────
MIDI ↔ note-sequence conversion utilities for MelodAI.

Uses music21 (primary) with a pretty_midi fallback for MIDI creation,
so the system works even in lightweight environments.
"""

import logging
from pathlib import Path
from typing import List, Dict, Optional

logger = logging.getLogger("MelodAI.MIDI")

# ── Optional imports ──────────────────────────────────────────────────────────
try:
    from music21 import (converter, instrument, note, chord, stream,
                         tempo, meter, key)
    MUSIC21_OK = True
except ImportError:
    MUSIC21_OK = False
    logger.warning("music21 not installed – MIDI creation uses pretty_midi fallback")

try:
    import pretty_midi
    PRETTY_MIDI_OK = True
except ImportError:
    PRETTY_MIDI_OK = False
    logger.warning("pretty_midi not installed")

# Genre → MIDI program numbers (General MIDI standard)
GENRE_PROGRAMS: Dict[str, int] = {
    "classical":  0,    # Acoustic Grand Piano
    "jazz":       32,   # Acoustic Bass (rhythm), or 1 = Bright Piano
    "piano":      0,    # Acoustic Grand Piano
    "lofi":       4,    # Electric Piano 1
    "electronic": 81,   # Lead 2 (Sawtooth)
}

# Genre → BPM defaults
GENRE_BPM: Dict[str, int] = {
    "classical":  90,
    "jazz":       110,
    "piano":      80,
    "lofi":       75,
    "electronic": 128,
}

# Mood → BPM multiplier
MOOD_BPM_MULT: Dict[str, float] = {
    "happy":      1.10,
    "sad":        0.85,
    "energetic":  1.25,
    "calm":       0.90,
    "mysterious": 0.95,
}


class MIDIConverter:
    """Handles MIDI ↔ note-string conversion."""

    # ── Public API ────────────────────────────────────────────────────────────

    def notes_to_midi(
        self,
        notes:     List[str],
        output_path: str,
        genre:     str = "classical",
        mood:      str = "calm",
        duration:  float = 0.5,
    ) -> str:
        """
        Convert a note sequence to a MIDI file.

        Parameters
        ----------
        notes       : List of note/chord strings (e.g. ["C4","0.4.7","G5"]).
        output_path : Destination .mid file path.
        genre       : Genre (affects instrument & BPM).
        mood        : Mood (affects BPM multiplier).
        duration    : Default note duration in quarter-note beats.

        Returns
        -------
        str  Path of the written MIDI file.
        """
        if MUSIC21_OK:
            return self._notes_to_midi_music21(notes, output_path, genre, mood, duration)
        elif PRETTY_MIDI_OK:
            return self._notes_to_midi_pretty(notes, output_path, genre, mood)
        else:
            raise RuntimeError("Neither music21 nor pretty_midi is installed.")

    def midi_to_notes(self, midi_path: str) -> List[str]:
        """
        Parse a MIDI file and return a list of note/chord strings.

        Parameters
        ----------
        midi_path : Path to .mid file.

        Returns
        -------
        List[str]  Sequence of note and chord identifiers.
        """
        if MUSIC21_OK:
            return self._midi_to_notes_music21(midi_path)
        elif PRETTY_MIDI_OK:
            return self._midi_to_notes_pretty(midi_path)
        else:
            raise RuntimeError("Neither music21 nor pretty_midi is installed.")

    # ── music21 implementations ───────────────────────────────────────────────

    def _notes_to_midi_music21(
        self,
        notes:       List[str],
        output_path: str,
        genre:       str,
        mood:        str,
        step:        float,
    ) -> str:
        """Build and write a music21 stream to MIDI."""
        elements = []
        offset   = 0.0

        bpm   = GENRE_BPM.get(genre, 90) * MOOD_BPM_MULT.get(mood, 1.0)
        t     = tempo.MetronomeMark(number=int(bpm))
        ts    = meter.TimeSignature("4/4")
        elements.extend([t, ts])

        # Add proper instrument mapping for the genre
        program = GENRE_PROGRAMS.get(genre, 0)
        inst = instrument.instrumentFromMidiProgram(program)
        elements.append(inst)

        for n in notes:
            try:
                element = self._parse_note_str(n, offset, step)
                if element:
                    elements.append(element)
            except Exception:
                pass
            offset += step

        s = stream.Stream(elements)
        s.write("midi", fp=output_path)
        logger.info(f"MIDI written to {output_path} ({len(notes)} notes, genre={genre}, mood={mood})")
        return output_path

    def _parse_note_str(self, n: str, offset: float, duration: float):
        """Parse a note string into a music21 Note or Chord."""
        if "." in n:
            # Chord (dot-separated normal-order integers)
            chord_notes = []
            for idx_str in n.split("."):
                try:
                    # Chords are stored as pitch class numbers (0-11). Offset by 60 (C4 octave) to make them audible.
                    nn = note.Note(int(idx_str) + 60)
                    chord_notes.append(nn)
                except Exception:
                    pass
            if chord_notes:
                c = chord.Chord(chord_notes)
                c.offset   = offset
                c.duration.quarterLength = duration
                return c
        elif n.isdigit():
            # Single note as MIDI pitch integer
            nn = note.Note(int(n))
            nn.offset = offset
            nn.duration.quarterLength = duration
            return nn
        else:
            # Named pitch string like "C4", "F#5"
            nn = note.Note(n)
            nn.offset = offset
            nn.duration.quarterLength = duration
            return nn
        return None

    def _midi_to_notes_music21(self, midi_path: str) -> List[str]:
        """Parse MIDI with music21 and return note/chord strings."""
        corpus = []
        try:
            score = converter.parse(midi_path)
            # Parse all notes and chords chronologically across all parts
            elements = score.flat.notes

            for element in elements:
                if isinstance(element, note.Note):
                    corpus.append(str(element.pitch))
                elif isinstance(element, chord.Chord):
                    corpus.append(".".join(str(n) for n in element.normalOrder))
        except Exception as e:
            logger.error(f"Failed to parse {midi_path}: {e}")
        return corpus

    # ── pretty_midi fallback implementations ─────────────────────────────────

    def _notes_to_midi_pretty(
        self,
        notes:       List[str],
        output_path: str,
        genre:       str,
        mood:        str,
    ) -> str:
        """Build a MIDI file with pretty_midi (fallback)."""
        bpm      = GENRE_BPM.get(genre, 90) * MOOD_BPM_MULT.get(mood, 1.0)
        program  = GENRE_PROGRAMS.get(genre, 0)
        pm       = pretty_midi.PrettyMIDI(initial_tempo=bpm)
        instr    = pretty_midi.Instrument(program=program)

        NOTE_MAP = {
            "C":  0,  "C#": 1,  "Db": 1,  "D":  2,  "D#": 3,  "Eb": 3,
            "E":  4,  "F":  5,  "F#": 6,  "Gb": 6,  "G":  7,  "G#": 8,
            "Ab": 8,  "A":  9,  "A#": 10, "Bb": 10, "B":  11,
        }

        beat_sec  = 60.0 / bpm
        step      = 0.5 * beat_sec
        cur_time  = 0.0

        for n in notes:
            midi_nums = []
            if "." in n:
                for part in n.split("."):
                    try:
                        midi_nums.append(int(part) + 60)
                    except ValueError:
                        pass
            elif n.isdigit():
                midi_nums.append(int(n))
            else:
                # Parse "C4", "F#3" etc.
                for name, val in NOTE_MAP.items():
                    if n.startswith(name):
                        rest = n[len(name):]
                        try:
                            octave    = int(rest)
                            midi_nums.append((octave + 1) * 12 + val)
                        except ValueError:
                            pass
                        break

            for midi_num in midi_nums:
                midi_num = max(21, min(108, midi_num))
                pn = pretty_midi.Note(
                    velocity=80,
                    pitch=midi_num,
                    start=cur_time,
                    end=cur_time + step * 0.9,
                )
                instr.notes.append(pn)
            cur_time += step

        pm.instruments.append(instr)
        pm.write(output_path)
        logger.info(f"MIDI written (pretty_midi) to {output_path}")
        return output_path

    def _midi_to_notes_pretty(self, midi_path: str) -> List[str]:
        """Parse MIDI with pretty_midi (fallback)."""
        corpus = []
        try:
            pm = pretty_midi.PrettyMIDI(midi_path)
            all_notes = []
            for instr in pm.instruments:
                if not instr.is_drum:
                    all_notes.extend(instr.notes)
            # Sort all notes chronologically by start time to keep proper note structure
            all_notes.sort(key=lambda x: x.start)
            for n in all_notes:
                corpus.append(str(n.pitch))
        except Exception as e:
            logger.error(f"Failed to parse {midi_path}: {e}")
        return corpus

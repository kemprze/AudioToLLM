# Project Cochlear
### A framework for transporting human auditory experience to an LLM

---

## The Core Question

How much of what a human listener experiences when hearing speech or music can be reconstructed and delivered to an LLM with meaningful fidelity?

Not transcription. Not classification. Reconstruction of the *perceptual experience* — the form and the content together, the way they arrive fused in the human ear.

---

## The Problem

Every interface between the audio signal and the LLM is a translation. Every translation is lossy. The question is where the losses happen and whether you can route around them.

- **Text only** → you get meaning, you lose everything else. Flat.
- **Raw binary audio** → ~30M tokens. Impossible.
- **Structured acoustic profile** → the middle path. Human-perceptual-level features. What a trained listener would consciously notice.

The goal is to find the minimum viable reconstruction of the human listening experience.

---

## The Three Layers

Every audio profile needs to carry three layers simultaneously:

1. **Text** — anchors meaning. The semantic skeleton.
2. **Prosodic shape per phrase** — pitch contour, energy, rhythm. *How* it was delivered. Where the stress fell, whether it was whispered or declared.
3. **Timbral fingerprint** — the voice itself. Its quality, texture, character. Colors everything above it.

Without 1: texture and emotion without meaning.
Without 2: the words but not the performance.
Without 3: the what and the how, but no body to the voice.

---

## Sessions

### Session 1 — Foundation (2026-03-22)
**Script:** `script.py` (v1)
**Output:** `audio_profile.txt`
**Test file:** `file.wav` (Robert Frost — "Stopping by Woods on a Snowy Evening", ElevenLabs voice "Rowan - gruff and raspy")

**Features captured:**
- Pitch contour (F0 via pyin, heavily subsampled — 11 values for 52s clip)
- MFCC mean (13 coefficients, whole-clip average)
- Spectral flatness (single value)
- Energy envelope (20 values)

**Findings:**
- Too coarse. Single values across the whole clip collapse all temporal information.
- No phrase structure, no word-level alignment, no emotional arc.
- Spectral flatness 0.0139 confirmed clean, tonal ElevenLabs voice.
- Pitch range (37–59Hz) suspiciously low — likely pyin tracking subharmonics.

---

### Session 2 — Speech/Poetry Pipeline (2026-03-24)
**Script:** `script.py` (v2)
**Outputs:** `audio_profile_elevenlabs.json`, `audio_profile_human.json`
**Test files:** `file.wav` (ElevenLabs), `file_human.wav` (Kem reading)

**Key decisions:**
- Switched from silence-based segmentation → Whisper phrase boundaries. More linguistically natural, less acoustic fragmentation.
- Added Whisper word-level timestamps (`word_timestamps=True`)
- Per-segment feature extraction (not whole-clip averages)
- JSON output format

**Features per segment:**
- `start_s`, `end_s`, `duration_s`
- `text` — Whisper transcript for that segment
- `words[]` — word-level timestamps
- `pitch_contour_hz` — 5–8 values per segment (pyin, C2–C5)
- `energy` — mean and max RMS
- `mfcc_mean` — 13 MFCC coefficients
- `spectral_centroid_hz`
- `spectral_flatness`

**ElevenLabs findings:**
- 7 segments, 34.7s
- Pitch nearly flat throughout — 65–67Hz, almost no variation
- "The darkest evening of the year" had the highest pitch (80Hz) — both the synthetic and human reader emphasized this line instinctively
- Final "sleep" had no recoverable pitch — it faded
- Spectral centroid high (4200–4700Hz) — bright, produced sound
- ElevenLabs phrasing inherited by silence detector caused over-splitting in v1; Whisper segmentation fixed this

**Human (Kem) findings:**
- 9 segments, 48.0s — took his time
- Pitch genuinely moves: 65–101Hz, real prosodic variation
- Vibrato-like rises on emotionally weighted moments
- Spectral centroid lower (2770–3430Hz) — warmer, darker voice
- Spectral flatness higher (0.003–0.01) — breath, room noise, natural texture
- Lisp visible as elevated flatness on sibilant-heavy segments
- The "harness bells" stanza was flattest — consonant clusters, concentration cost the prosody
- Final repetition of "sleep" had active pitch movement — leaned in where ElevenLabs faded
- Whisper heard "she" instead of "he" — gender bias on non-native male voice
- Misreads: "little house" / "little horse", "downy flake" / "donif lake" — lisp + non-native phoneme shapes

**Key insight:** Both readers (human and synthetic) independently emphasized the same line ("the darkest evening of the year"). Emotional weight is detectable in the data.

**Note:** Przemek's lisp is pre-surgery. A post-surgery recording of the same poem will serve as a longitudinal comparison — same voice, different articulation, measurable change in sibilant spectral profile.

---

### Session 3 — Vocal Music Pipeline (2026-03-24)
**Script:** `script_music.py`
**Output:** `audio_profile_music.json`
**Test file:** `Paramore - Still Into You (Studio Vocals).wav` (studio isolated vocals, no instrumentation, 3:46)

**Key decisions:**
- Separate script for music — different vocabulary, different features
- Pitch range expanded: C3–C6 (Hayley Williams' full range)
- Note-level segmentation within Whisper phrase segments
- Vibrato detection (rate in Hz, depth in cents)
- Interval tracking between consecutive notes (semitones)
- Chroma features (12 pitch classes, harmonic fingerprint per segment)
- Lyrics fed as Whisper `initial_prompt` to anchor transcription
- Hallucinated non-ASCII segments filtered out

**Features per lyric segment:**
- `start_s`, `end_s`, `duration_s`
- `text`, `words[]`
- `note_count`
- `pitch_range_hz` (min/max)
- `notes[]` — per note:
  - `start_s`, `end_s`, `duration_s`
  - `mean_hz`, `note_name` (e.g. "G#4")
  - `min_hz`, `max_hz`
  - `pitch_contour_hz`
  - `stability` (0–1, low std relative to mean)
  - `interval_from_prev_semitones`
  - `vibrato` (rate_hz, depth_cents — or null)
- `mfcc_mean`
- `spectral_centroid_hz`
- `spectral_flatness`
- `energy` (mean_rms, max_rms)
- `chroma_mean` (12 values, C through B)

**Global metadata:**
- `pitch_stats` — overall min/max/mean Hz, note names, total notes detected

**Findings:**
- 28 clean lyric segments, 286 notes detected
- Full range C3–C6 captured (Hayley's actual range)
- Mean pitch 402.6Hz (~G4) — sits high, as expected for her voice
- Emotional peak correctly identified: "Baby, not a day goes by" (180s) — highest energy (0.1398 RMS) AND highest pitch (970Hz, G#5)
- Second verse carries most vibrato — "and to your favorite song we sang along" has 7 consecutive vibrato notes. Most intimate lyrical moment, most expressive vocal technique. Correlated.
- Bridge ("some things just make sense") is lower, steadier — a reset before the final chorus
- Largest interval jump: 21 semitones in "But when our fingers interlock" — nearly two octaves in a single phrase
- Whisper struggles with sung vowels even with lyrics prompt — some transcription drift remains

**Key insight:** The data reads the song's shape. The emotional arc, the peak moment, the intimate passage, the athletic interval jumps — all visible without listening.

---

## What's Still Missing

### For speech/poetry:
- Formant tracking (F1/F2) — vowel identity and vocal tract shape
- Breath detection — silence between phrases as expressive data, not just absence
- Sentence-level prosodic labels (question, statement, emphasis)

### For vocal music:
- Harmonic context — a note means something different under a major chord vs a minor chord. Without instrumentation, we can't know the harmonic meaning of a pitch.
- Production layer — reverb, compression, stereo width. A dry vocal and a reverb-soaked vocal of the same notes feel completely different. Currently invisible.
- Phrase-level emotional labeling — high vibrato + high pitch + high energy = what, exactly?

### For full tracks (next frontier):
- Source separation (`demucs`) — split vocals, bass, harmony, drums into independent streams
- Per-channel analysis — analyze each independently, then reassemble
- Chroma against full harmonic content — what chord is underneath the vocal note?
- Bass as a voice — especially relevant for Jamiroquai ("Travelling Without Moving")
- Beat/tempo tracking — rhythmic grid, groove, syncopation
- Onset strength — where the rhythm hits, how hard

---

## The Layers of a Full Track Profile

```
track
├── metadata (tempo, key, duration, structure)
├── vocals
│   ├── lyric_segments (text + word timestamps)
│   └── notes (pitch, vibrato, intervals, timbre)
├── harmony (chroma over time, chord progression)
├── bass (pitch contour, rhythm, relationship to harmony)
├── percussion (beat positions, onset strength, groove)
└── production (energy envelope, spectral width, reverb estimate)
```

---

## Test Files

| File | Type | Notes |
|------|------|-------|
| `file.wav` | ElevenLabs TTS | Frost poem, "Rowan" voice |
| `file_human.wav` | Human (Kem) | Same poem, non-native, pre-surgery |
| `Paramore - Still Into You (Studio Vocals).wav` | Studio vocals | Isolated, no instrumentation |

**Planned:**
- `file_human_post_surgery.wav` — same poem, post-surgery, longitudinal comparison
- Full track with instrumentation (Jamiroquai — "Travelling Without Moving")

---

## Dependencies

```
librosa==0.10.1
soundfile==0.12.1
numpy>=1.24.0
scipy>=1.10.0
openai-whisper==20250625
torch==2.8.0
```

**Planned:**
- `demucs` — source separation for full tracks

---

## The Philosophical Frame

The human listener receives content and form simultaneously and involuntarily. They don't choose to hear the words and then separately process the timbre — it arrives as one fused thing. The meaning and the feeling are inseparable at the point of reception.

This project is an attempt to reconstruct that fusion artificially, because on the LLM side the channels are separate by necessity.

The gap being measured is not "can an LLM understand audio" — it's "how much of the human listening experience can be reconstructed through structured data." That is a more interesting question.

The poetry test case is the calibration. If the profile of a Frost poem read by a human allows the LLM to say something about the reading that goes beyond what the text alone would give — that is a meaningful result.

The music test case is the destination. "Travelling Without Moving" has no lyrics that matter the way the bassline matters. When we can deliver that bassline in a form that lets the LLM feel its weight and groove and relationship to the harmony above it — that is the cannon going through the wall.

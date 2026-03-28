# Project Cochlear
### A structured acoustic interface layer between audio signals and language models

---

## The Core Question

How much of what a human listener experiences when hearing speech or music can be reconstructed and delivered to a language model with meaningful fidelity?

Not transcription. Not classification. Reconstruction of perceptual structure — the form and the content together, the way they arrive fused in the human ear.

---

## The Analogy

The cochlear implant is not a metaphor used for colour. It is a precise description of the problem being solved.

The biological hearing chain runs: pinna → eardrum → ossicles → cochlea → basilar membrane → hair cells → auditory nerve. The cochlear implant bypasses the point of transduction failure and delivers electrical signal directly to the auditory nerve. The interface changes; the brain adapts. The device does not restore phenomenological hearing in the philosophical sense. What it does, demonstrably, is work.

The parallel for language models: language is a lossy description of sound from the outside. Raw binary audio is on the order of 30 million tokens for a short clip — computationally impossible. The question is whether there is a middle path: a structured representation that sits closer to the signal than language description, without the prohibitive cost of the raw waveform.

This project is an attempt to build that middle path.

---

## The Linguistic Case

The theoretical basis for this approach is not novel — it is borrowed from two established frameworks in cognitive linguistics.

Sperber and Wilson's Relevance Theory holds that utterance interpretation is not a process of decoding linguistic content alone. It is a process of inferring the speaker's communicative intention from the most relevant combination of linguistic and contextual cues available. Prosodic features — stress placement, intonation contour, rhythm, vocal quality — are primary inputs to this inference, not supplementary decoration. The sentence *I didn't say he stole the money* carries seven distinct communicative meanings depending solely on which word receives primary stress. None of those distinctions survive transcription. The text is identical; the intent is not.

Langacker's Current Discourse Space formalises the shared mental context that interlocutors maintain across an exchange — the grounded frame within which each utterance is positioned and interpreted. Vocal characteristics contribute to that grounding. The same sentence spoken with hesitation, urgency, or flat affect occupies a different position in the discourse space and licenses different inferences from the listener.

The acoustic features this framework extracts — pitch contour, energy envelope, timbral fingerprint — are instrumental proxies for exactly the information these theories identify as load-bearing for meaning. That is the design rationale, not a coincidence.

A pipeline that discards this layer at the transcription step is not merely lossy in an engineering sense. It is discarding what linguists have long recognised as constitutive of communicative intent.

---

## The Architecture

Every audio profile produced by this framework carries three layers simultaneously:

1. **Text** — the semantic skeleton. Anchors meaning. Provided by Whisper's phrase-level and word-level segmentation.
2. **Prosodic shape** — pitch contour, energy envelope, rhythm. *How* the phrase was delivered. Where stress fell, whether it rose or fell, how long the pauses were.
3. **Timbral fingerprint** — the voice's character: MFCC coefficients, spectral centroid, spectral flatness. The texture that colours everything above it.

Remove any one layer: without text, you have emotion without meaning. Without prosody, you have the words but not the performance. Without timbre, you have the what and the how, but no body to the voice.

The output is a structured JSON profile, segmented by Whisper's natural phrase boundaries, with per-segment acoustic features aligned to word-level timestamps.

---

## What Has Been Built

### Speech and Poetry Pipeline — `script.py`

Designed for spoken audio. Uses Whisper for phrase and word segmentation, then extracts per-segment acoustic features:

- `pitch_contour_hz` — pyin F0 tracking, 5–8 values per segment
- `energy` — mean and max RMS
- `mfcc_mean` — 13 MFCC coefficients (timbral fingerprint)
- `spectral_centroid_hz` — brightness indicator
- `spectral_flatness` — tonal clarity vs. breath and noise

**Test cases:** Two readings of Robert Frost's *Stopping by Woods on a Snowy Evening* — one by ElevenLabs TTS ("Rowan", gruff and raspy), one by a human reader (non-native, pre-surgery lisp). Same text, different voices, directly comparable profiles.

### Vocal Music Pipeline — `script_music.py`

Designed for singing. Extends the speech pipeline with note-level analysis within Whisper phrase segments:

- `notes[]` — per-note pitch, note name, stability, contour, interval from previous note
- `vibrato` — rate in Hz and depth in cents where detected
- `chroma_mean` — 12-value harmonic fingerprint per segment
- Global pitch statistics (range, mean, total notes detected)

**Test case:** Paramore — *Still Into You* (studio isolated vocals, no instrumentation, 3:46).

---

## What the Data Shows

**Prosody and emotional weight transfer reasonably well.** Both the synthetic and human reader independently emphasised the same line — "the darkest evening of the year" — with measurably higher pitch. Emotional weight appears to be recoverable from the acoustic profile without prior knowledge of the text's meaning.

**Timbral differences between speakers are visible and interpretable.** The human reader's higher spectral flatness reflects breath, room noise, and natural texture. A pre-existing lisp manifests as elevated flatness on sibilant-heavy segments. The ElevenLabs voice's clean tonal quality shows up as expected low flatness values. These are not inferences — they are directly readable from the data.

**Vocal music carries its emotional arc in the numbers.** In the Paramore analysis, the emotional peak of the song — "baby, not a day goes by" — had simultaneously the highest RMS energy and the highest pitch of any segment. The most intimate passage carried the most vibrato. The bridge functioned as a reset: lower, steadier, before the final chorus. This structure was visible in the profile without listening to the track.

**Word-level phonemic content did not transfer.** The windows are too wide and the formant tracking too coarse to recover phonemic transitions. Vowel identity and consonant boundaries live in F1/F2 transition dynamics at 20–50ms resolution; the current pipeline averages across whole phrases. This is a known limitation, not an unexpected result, and it defines the next stage of development.

---

## What This Is Not Claiming

This framework does not give a language model auditory perception in the phenomenological sense. Whether that is achievable, or even a coherent goal, is a separate question.

What it demonstrates is that structured acoustic feature extraction produces a representation that an LLM can reason about — one that preserves signal that language description discards. Prosodic shape, timbral character, emotional arc, vocal technique: these cross the interface. The question of whether that constitutes *hearing* is philosophical. The question of whether it enables more accurate and more complete reasoning about audio than text transcription alone is empirical, and the answer so far is: yes, for certain classes of information.

---

## Practical Constraints

**Data privacy.** Raw audio samples are personal data — particularly voice recordings. The on-device processing model addresses this directly: acoustic feature extraction runs locally, and only the derived numerical profile is transmitted. The MFCC vector and pitch contour are not the voice recording; they are a derived analytical representation. The legal and ethical surface area is meaningfully smaller.

**Copyright.** Audio analysis using short fragments for non-commercial research purposes falls within fair use doctrine in the US (all four factors favour this use: non-commercial purpose, small amount of the work, transformative process, no market substitution) and the DSM Directive's research exception in the EU. The output — a numerical feature profile — is not a reproduction of the copyrighted work. Commercialisation would require a licensing strategy; that is a problem for a later stage of development, not a current one.

**Scope.** The current implementation covers vocal audio only: speech and singing. Instrumental analysis is the natural next frontier. The enabling technology exists — source separation tools like Demucs can isolate vocals, bass, drums, and harmony from a mixed track — but it has not been integrated yet. Vocal audio was the right place to start: it carries the densest semantic signal, it has the richest established research literature, and it maps most directly to the use cases described below.

---

## Where This Could Go

**Intent recognition from audio.** The dominant pipeline for audio analysis is audio → transcript → analysis. This approach discards everything that transcription does not capture: tone, hesitation, stress placement, breath patterns. An alternative pipeline — audio → structured acoustic profile → LLM reasoning — preserves paralinguistic information and makes intent inference possible without a transcription step. Urgency, hesitation, question versus statement, emotional register: these are not in the text.

**Vocal coaching.** A model that can reason about pitch stability, breath support, vibrato control, and timbral consistency across takes can provide structured feedback on vocal performance. This requires pushing the pipeline to finer temporal resolution and adding formant tracking, but the architecture supports it.

**Vocal transformation tracking.** Pre- and post-comparison of the same speaker at different points in time — whether due to voice training (including transgender voice development), surgical intervention, neurological change, or ageing — produces directly comparable profiles. Spectral flatness, formant position, pitch range, sibilant character: all of these shift measurably. The Frost poem read by the same speaker before and after surgery serves as a built-in longitudinal test case for this project. No existing tool does this analysis in a form that is accessible and interpretable by a non-specialist.

---

## What Is Next

- Formant tracking (F1/F2) at 20–50ms windows — phonemic content
- Breath detection — expressive silence as data
- Source separation via Demucs — full track analysis
- Harmonic context — chord under the note

---

## Dependencies

```
librosa==0.10.1
soundfile==0.12.1
numpy>=1.24.0
scipy>=1.10.0
openai-whisper
torch
```

Python 3.10+. GPU recommended for Whisper on longer files; CPU works.

---

## Files

| File | Description |
|------|-------------|
| `script.py` | Speech and poetry pipeline |
| `script_music.py` | Vocal music pipeline |
| `audio_profile_elevenlabs.json` | ElevenLabs reading of Frost |
| `audio_profile_human.json` | Human reading of Frost |
| `audio_profile_music.json` | Paramore — Still Into You (studio vocals) |
| `PROJECT_COCHLEAR.md` | Development log — sessions, findings, architecture notes |

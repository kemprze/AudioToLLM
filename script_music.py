import librosa
import numpy as np
import whisper
import json
import os

def hz_to_note(hz):
    """Convert Hz to nearest musical note name."""
    if hz <= 0:
        return None
    return librosa.hz_to_note(hz)

def detect_vibrato(pitch_sequence, sr=48000, hop_length=512):
    """Detect vibrato in a pitch sequence — oscillation rate and depth."""
    if len(pitch_sequence) < 8:
        return None

    # Detrend to isolate oscillation
    trend = np.linspace(pitch_sequence[0], pitch_sequence[-1], len(pitch_sequence))
    oscillation = pitch_sequence - trend

    depth_cents = round(float(np.std(oscillation) * 100 / np.mean(pitch_sequence)), 2) if np.mean(pitch_sequence) > 0 else 0

    # Rough rate estimate via zero crossings of oscillation
    zero_crossings = np.where(np.diff(np.sign(oscillation)))[0]
    if len(zero_crossings) >= 2:
        avg_period_frames = np.mean(np.diff(zero_crossings)) * 2
        rate_hz = round((sr / hop_length) / avg_period_frames, 2)
    else:
        rate_hz = 0.0

    if depth_cents < 5 or rate_hz < 3 or rate_hz > 12:
        return None  # Not convincing vibrato

    return {
        "rate_hz": rate_hz,
        "depth_cents": depth_cents
    }

def analyze_note_segments(f0, voiced_flag, sr, hop_length=512, min_note_duration=0.08):
    """
    Group consecutive voiced frames into note segments.
    Detect pitch, note name, stability, vibrato, and transitions.
    """
    frame_duration = hop_length / sr
    notes = []
    current_note = []

    for i, (freq, voiced) in enumerate(zip(f0, voiced_flag)):
        if voiced and not np.isnan(freq):
            current_note.append((i, freq))
        else:
            if len(current_note) * frame_duration >= min_note_duration:
                notes.append(current_note)
            current_note = []

    if len(current_note) * frame_duration >= min_note_duration:
        notes.append(current_note)

    result = []
    for note_frames in notes:
        indices, freqs = zip(*note_frames)
        freqs = np.array(freqs)

        start_s = round(indices[0] * frame_duration, 3)
        end_s = round(indices[-1] * frame_duration, 3)
        duration_s = round(end_s - start_s, 3)

        mean_hz = float(np.mean(freqs))
        min_hz = float(np.min(freqs))
        max_hz = float(np.max(freqs))

        # Pitch stability — low std relative to mean = stable note
        stability = round(1.0 - min(float(np.std(freqs)) / mean_hz, 1.0), 3)

        # Sample contour (up to 8 points)
        num_points = min(8, len(freqs))
        indices_sample = np.linspace(0, len(freqs) - 1, num_points, dtype=int)
        contour = freqs[indices_sample].round(1).tolist()

        # Interval from previous note
        interval_semitones = None
        if result:
            prev_mean = result[-1]["mean_hz"]
            if prev_mean > 0:
                interval_semitones = round(12 * np.log2(mean_hz / prev_mean), 2)

        vibrato = detect_vibrato(freqs)

        result.append({
            "start_s": start_s,
            "end_s": end_s,
            "duration_s": duration_s,
            "mean_hz": round(mean_hz, 1),
            "note_name": hz_to_note(mean_hz),
            "min_hz": round(min_hz, 1),
            "max_hz": round(max_hz, 1),
            "pitch_contour_hz": contour,
            "stability": stability,
            "interval_from_prev_semitones": interval_semitones,
            "vibrato": vibrato
        })

    return result

def analyze_segment_timbre(y, sr, start_s, end_s):
    """Extract timbral features for a lyric phrase segment."""
    start_sample = int(start_s * sr)
    end_sample = int(end_s * sr)
    y_seg = y[start_sample:end_sample]

    if len(y_seg) < 512:
        return {}

    mfccs = librosa.feature.mfcc(y=y_seg, sr=sr, n_mfcc=13)
    mfcc_mean = np.mean(mfccs, axis=1).round(2).tolist()

    spectral_centroid = librosa.feature.spectral_centroid(y=y_seg, sr=sr)[0]
    spectral_flatness = librosa.feature.spectral_flatness(y=y_seg)[0]

    rms = librosa.feature.rms(y=y_seg)[0]
    chroma = librosa.feature.chroma_cqt(y=y_seg, sr=sr)
    chroma_mean = np.mean(chroma, axis=1).round(3).tolist()

    return {
        "mfcc_mean": mfcc_mean,
        "spectral_centroid_hz": round(float(np.mean(spectral_centroid)), 1),
        "spectral_flatness": round(float(np.mean(spectral_flatness)), 4),
        "energy": {
            "mean_rms": round(float(np.mean(rms)), 4),
            "max_rms": round(float(np.max(rms)), 4)
        },
        "chroma_mean": chroma_mean  # 12 values, one per pitch class C through B
    }

def generate_music_profile(file_path, output_name="audio_profile_music.json", whisper_model="base", lyrics_prompt=None):
    if not os.path.exists(file_path):
        print(f"Error: {file_path} not found.")
        return

    print("Loading audio...")
    y, sr = librosa.load(file_path, sr=None)
    duration = round(len(y) / sr, 3)

    print("Running Whisper transcription...")
    model = whisper.load_model(whisper_model)
    result = model.transcribe(file_path, word_timestamps=True, initial_prompt=lyrics_prompt)
    full_transcript = result["text"].strip()

    print("Tracking pitch (this may take a moment)...")
    hop_length = 512
    f0, voiced_flag, voiced_probs = librosa.pyin(
        y,
        fmin=librosa.note_to_hz('C3'),   # Hayley's low end
        fmax=librosa.note_to_hz('C6'),   # Hayley's high end
        hop_length=hop_length,
        sr=sr
    )

    print("Detecting notes...")
    notes = analyze_note_segments(f0, voiced_flag, sr, hop_length)

    print("Building lyric segments with timbre...")
    lyric_segments = []
    for seg in result["segments"]:
        start_s = round(seg["start"], 3)
        end_s = round(seg["end"], 3)
        text = seg["text"].strip()

        words = [
            {
                "word": w["word"].strip(),
                "start_s": round(w["start"], 3),
                "end_s": round(w["end"], 3)
            }
            for w in seg.get("words", [])
        ]

        # Notes that fall within this lyric segment
        segment_notes = [
            n for n in notes
            if n["start_s"] >= start_s - 0.05 and n["end_s"] <= end_s + 0.05
        ]

        timbre = analyze_segment_timbre(y, sr, start_s, end_s)

        # Skip segments where Whisper hallucinated non-Latin characters or produced no real words
        if not text or not any(c.isascii() and c.isalpha() for c in text):
            continue

        lyric_segments.append({
            "start_s": start_s,
            "end_s": end_s,
            "duration_s": round(end_s - start_s, 3),
            "text": text,
            "words": words,
            "note_count": len(segment_notes),
            "pitch_range_hz": {
                "min": round(min((n["min_hz"] for n in segment_notes), default=0), 1),
                "max": round(max((n["max_hz"] for n in segment_notes), default=0), 1)
            },
            "notes": segment_notes,
            **timbre
        })

    # Global pitch stats
    clean_f0 = f0[~np.isnan(f0)]
    pitch_stats = {
        "overall_min_hz": round(float(np.min(clean_f0)), 1) if len(clean_f0) else 0,
        "overall_max_hz": round(float(np.max(clean_f0)), 1) if len(clean_f0) else 0,
        "overall_mean_hz": round(float(np.mean(clean_f0)), 1) if len(clean_f0) else 0,
        "overall_min_note": hz_to_note(float(np.min(clean_f0))) if len(clean_f0) else None,
        "overall_max_note": hz_to_note(float(np.max(clean_f0))) if len(clean_f0) else None,
        "total_notes_detected": len(notes)
    }

    profile = {
        "metadata": {
            "source_file": file_path,
            "sample_rate": sr,
            "duration_s": duration,
            "whisper_model": whisper_model,
            "full_transcript": full_transcript,
            "pitch_stats": pitch_stats
        },
        "lyric_segments": lyric_segments
    }

    with open(output_name, "w") as f:
        json.dump(profile, f, indent=2)

    print(f"Done. Profile saved to: {output_name}")
    print(f"  Lyric segments: {len(lyric_segments)}")
    print(f"  Total notes detected: {len(notes)}")
    print(f"  Pitch range: {pitch_stats['overall_min_note']} - {pitch_stats['overall_max_note']}")

# Lyrics prompt to anchor Whisper transcription
LYRICS = """Can't count the years on one hand
That we've been together
I need the other one to hold you
Make you feel, make you feel better
It's not a walk in the park
To love each other
But when our fingers interlock,
Can't deny, can't deny you're worth it
'Cause after all this time I'm still into you
I should be over all the butterflies
But I'm into you (I'm into you)
And baby even on our worst nights
I'm into you (I'm into you)
Let 'em wonder how we got this far
'Cause I don't really need to wonder at all
Yeah, after all this time I'm still into you
Recount the night that
I first met your mother
And on the drive back to my house
I told you that, I told you that I loved ya
You felt the weight of the world
Fall off your shoulder
And to your favorite song
We sang along to the start of forever
And after all this time I'm still into you
I should be over all the butterflies
But I'm into you (I'm into you)
And baby even on our worst nights
I'm into you (I'm into you)
Let 'em wonder how we got this far
'Cause I don't really need to wonder at all
Yeah, after all this time I'm still into you
Well, some things just, some things just make sense
And one of those is you and I (Hey)
Some things just, some things just make sense
And even after all this time (Hey)
I'm into you, baby, not a day goes by
That I'm not into you
I should be over all the butterflies
But I'm into you (I'm into you)
And baby even on our worst nights
I'm into you (I'm into you)
Let 'em wonder how we got this far
'Cause I don't really need to wonder at all
Yeah, after all this time
I'm still into you
I'm still into you
I'm still into you"""

# Run
generate_music_profile(
    "Paramore - Still Into You (Studio Vocals).wav",
    lyrics_prompt=LYRICS
)

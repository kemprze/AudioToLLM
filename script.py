import librosa
import numpy as np
import whisper
import json
import os

def get_whisper_segments(whisper_result):
    """Use Whisper's own phrase segments as boundaries."""
    segments = []
    for seg in whisper_result["segments"]:
        start_s = round(seg["start"], 3)
        end_s = round(seg["end"], 3)
        segments.append((start_s, end_s))
    return segments

def analyze_segment(y, sr, start_s, end_s):
    """Extract acoustic features for a single segment."""
    start_sample = int(start_s * sr)
    end_sample = int(end_s * sr)
    y_seg = y[start_sample:end_sample]

    # Pitch contour
    f0, voiced_flag, _ = librosa.pyin(y_seg,
                                       fmin=librosa.note_to_hz('C2'),
                                       fmax=librosa.note_to_hz('C5'))
    clean_f0 = f0[~np.isnan(f0)]
    num_points = min(8, len(clean_f0))
    if num_points > 0:
        indices = np.linspace(0, len(clean_f0) - 1, num_points, dtype=int)
        pitch_contour = clean_f0[indices].round(1).tolist()
    else:
        pitch_contour = []

    # Energy
    rms = librosa.feature.rms(y=y_seg)[0]
    energy = {
        "mean_rms": round(float(np.mean(rms)), 4),
        "max_rms": round(float(np.max(rms)), 4)
    }

    # Timbre (MFCC)
    mfccs = librosa.feature.mfcc(y=y_seg, sr=sr, n_mfcc=13)
    mfcc_mean = np.mean(mfccs, axis=1).round(2).tolist()

    # Spectral features
    spectral_centroid = librosa.feature.spectral_centroid(y=y_seg, sr=sr)[0]
    spectral_flatness = librosa.feature.spectral_flatness(y=y_seg)[0]

    return {
        "pitch_contour_hz": pitch_contour,
        "energy": energy,
        "mfcc_mean": mfcc_mean,
        "spectral_centroid_hz": round(float(np.mean(spectral_centroid)), 1),
        "spectral_flatness": round(float(np.mean(spectral_flatness)), 4)
    }

def assign_words_to_segments(whisper_words, segments):
    """Map Whisper word-level timestamps to phrase segments."""
    result = [[] for _ in segments]
    for w in whisper_words:
        word_start = w.get("start", 0)
        word_end = w.get("end", 0)
        for i, (seg_start, seg_end) in enumerate(segments):
            if word_start >= seg_start - 0.1 and word_end <= seg_end + 0.1:
                result[i].append({
                    "word": w["word"].strip(),
                    "start_s": round(word_start, 3),
                    "end_s": round(word_end, 3)
                })
                break
    return result

def generate_profile(file_path, output_name="audio_profile.json", whisper_model="base"):
    if not os.path.exists(file_path):
        print(f"Error: {file_path} not found.")
        return

    print("Loading audio...")
    y, sr = librosa.load(file_path, sr=None)
    duration = round(len(y) / sr, 3)

    print("Running Whisper transcription...")
    model = whisper.load_model(whisper_model)
    result = model.transcribe(file_path, word_timestamps=True)

    # Extract word-level data from Whisper
    whisper_words = []
    for segment in result["segments"]:
        for w in segment.get("words", []):
            whisper_words.append(w)

    full_transcript = result["text"].strip()

    print("Extracting Whisper phrase segments...")
    segments = get_whisper_segments(result)

    print(f"Found {len(segments)} segments. Analyzing...")
    word_map = assign_words_to_segments(whisper_words, segments)

    output_segments = []
    for i, (start_s, end_s) in enumerate(segments):
        words = word_map[i]
        text = " ".join(w["word"] for w in words) if words else ""

        features = analyze_segment(y, sr, start_s, end_s)

        output_segments.append({
            "index": i,
            "start_s": start_s,
            "end_s": end_s,
            "duration_s": round(end_s - start_s, 3),
            "text": text,
            "words": words,
            **features
        })

    profile = {
        "metadata": {
            "source_file": file_path,
            "sample_rate": sr,
            "duration_s": duration,
            "total_segments": len(segments),
            "whisper_model": whisper_model,
            "full_transcript": full_transcript
        },
        "segments": output_segments
    }

    with open(output_name, "w") as f:
        json.dump(profile, f, indent=2)

    print(f"Done. Profile saved to: {output_name}")

# Run
generate_profile("file.wav", output_name="audio_profile_elevenlabs.json")
generate_profile("file_human.wav", output_name="audio_profile_human.json")

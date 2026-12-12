"""
LibriSpeech 1-4 speaker mixture generator and energy-based frame-label builder
matching Section 4.1 of MASDS (MASDS-Systems-v3.0).

Expects 16-kHz 16-bit mono PCM WAV files organized as:
    <split_dir>/<speaker_id>/<chapter_id>/*.wav
"""
import argparse
import json
import math
import random
import statistics
import struct
import wave
from pathlib import Path

SR = 16000
WIN_LEN = 400       # 25 ms at 16 kHz
HOP_LEN = 160       # 10 ms at 16 kHz
DIP_MAX_FRAMES = 5  # 50 ms = 5 x 10-ms frames
OUT_SUBSAMPLE = 10  # 100 ms = 10 x 10-ms frames


def read_wav_mono16(path: Path):
    with wave.open(str(path), "rb") as wf:
        assert wf.getnchannels() == 1 and wf.getsampwidth() == 2 and wf.getframerate() == SR
        raw = wf.readframes(wf.getnframes())
    samples = struct.unpack(f"<{len(raw) // 2}h", raw)
    return [s / 32768.0 for s in samples]


def write_wav_mono16(path: Path, samples):
    peak = max((abs(x) for x in samples), default=1.0)
    scale = 0.99 / peak if peak > 0.99 else 1.0
    pcm = [max(-32768, min(32767, int(round(x * scale * 32767.0)))) for x in samples]
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(struct.pack(f"<{len(pcm)}h", *pcm))


def source_vad_10ms(samples):
    """Mark 10-ms frames active if log-energy > max(E_med - 18 dB, -65 dB), filling <=50-ms dips."""
    n_frames = max(0, (len(samples) - WIN_LEN) // HOP_LEN + 1)
    if n_frames == 0:
        return []
    energies_db = []
    for idx in range(n_frames):
        seg = samples[idx * HOP_LEN : idx * HOP_LEN + WIN_LEN]
        msq = sum(x * x for x in seg) / WIN_LEN
        energies_db.append(10.0 * math.log10(max(msq, 1e-12)))
    e_med = statistics.median(energies_db)
    thresh = max(e_med - 18.0, -65.0)
    active = [1 if e > thresh else 0 for e in energies_db]

    i = 0
    while i < n_frames:
        if active[i] == 0:
            j = i
            while j < n_frames and active[j] == 0:
                j += 1
            if i > 0 and j < n_frames and (j - i) <= DIP_MAX_FRAMES:
                for k in range(i, j):
                    active[k] = 1
            i = j
        else:
            i += 1
    return active


def build_split_manifest(split_dir: Path, out_dir: Path, split_name: str,
                         mixes_per_cond: int, seed: int = 42, write_audio: bool = False):
    rng = random.Random(seed)
    spk_utts = {}
    for spk_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        wavs = sorted(spk_dir.rglob("*.wav"))
        if wavs:
            spk_utts[spk_dir.name] = wavs

    speakers = sorted(spk_utts.keys())
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / f"{split_name}_seed{seed}.jsonl"

    with open(manifest_path, "w", encoding="utf-8") as mf:
        for num_spk in (1, 2, 3, 4):
            for m_idx in range(mixes_per_cond):
                mix_id = f"{split_name}_{num_spk}spk_{m_idx:04d}"
                chosen_spks = rng.sample(speakers, num_spk)
                source_ids, onsets, silences_all, gains_db = [], [], [], []
                tracks_10ms, tracks_wav = [], []

                for spk in chosen_spks:
                    pool = spk_utts[spk]
                    n_utt = rng.randint(10, 20)
                    chosen_wavs = rng.sample(pool, n_utt) if len(pool) >= n_utt else [rng.choice(pool) for _ in range(n_utt)]
                    onset_s = round(rng.uniform(0.0, 5.0), 3)
                    gain_db = round(rng.uniform(-5.0, 5.0), 3)
                    gain_lin = 10.0 ** (gain_db / 20.0)
                    silences = [round(rng.expovariate(1.0 / 2.0), 3) for _ in range(n_utt - 1)]

                    source_ids.append([str(w.relative_to(split_dir)) for w in chosen_wavs])
                    onsets.append(onset_s)
                    silences_all.append(silences)
                    gains_db.append(gain_db)

                    t_act = [0] * int(round(onset_s * 100))
                    t_wav = [0.0] * int(round(onset_s * SR)) if write_audio else []
                    for u_i, wpath in enumerate(chosen_wavs):
                        sig = read_wav_mono16(wpath)
                        t_act.extend(source_vad_10ms(sig))
                        if write_audio:
                            t_wav.extend(x * gain_lin for x in sig)
                        if u_i < n_utt - 1:
                            t_act.extend([0] * int(round(silences[u_i] * 100)))
                            if write_audio:
                                t_wav.extend([0.0] * int(round(silences[u_i] * SR)))
                    tracks_10ms.append(t_act)
                    if write_audio:
                        tracks_wav.append(t_wav)

                max_10ms = max(len(t) for t in tracks_10ms)
                n_100ms = math.ceil(max_10ms / OUT_SUBSAMPLE)
                labels_100ms = []
                for k in range(num_spk):
                    t_pad = tracks_10ms[k] + [0] * (n_100ms * OUT_SUBSAMPLE - len(tracks_10ms[k]))
                    labels_100ms.append([
                        1 if any(t_pad[f * OUT_SUBSAMPLE : (f + 1) * OUT_SUBSAMPLE]) else 0
                        for f in range(n_100ms)
                    ])

                lbl_file = out_dir / "labels" / f"{mix_id}.json"
                lbl_file.parent.mkdir(parents=True, exist_ok=True)
                with open(lbl_file, "w", encoding="utf-8") as lf:
                    json.dump({"mixture_id": mix_id, "frame_step_s": 0.1, "Y": labels_100ms}, lf)

                if write_audio:
                    max_s = max(len(w) for w in tracks_wav)
                    mix_sig = [0.0] * max_s
                    for w in tracks_wav:
                        for idx, val in enumerate(w):
                            mix_sig[idx] += val
                    wav_out = out_dir / "wav" / f"{mix_id}.wav"
                    wav_out.parent.mkdir(parents=True, exist_ok=True)
                    write_wav_mono16(wav_out, mix_sig)

                rec = {
                    "mixture_id": mix_id,
                    "split": split_name,
                    "num_speakers": num_spk,
                    "speaker_ids": chosen_spks,
                    "source_utterance_ids": source_ids,
                    "onset_offsets_s": onsets,
                    "intra_speaker_silences_s": silences_all,
                    "relative_gains_db": gains_db,
                    "duration_s": round(n_100ms * 0.1, 1),
                    "frame_label_ref": str(lbl_file.relative_to(out_dir))
                }
                mf.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Generate LibriSpeech 1-4 speaker mixtures (seed 42).")
    ap.add_argument("--split_dir", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--split_name", type=str, required=True,
                    choices=["train-clean-100", "train-clean-360", "dev-clean", "test-clean"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--write_audio", action="store_true")
    args = ap.parse_args()
    per_cond = 424 if args.split_name.startswith("train") else 500
    build_split_manifest(args.split_dir, args.out_dir, args.split_name, per_cond, args.seed, args.write_audio)

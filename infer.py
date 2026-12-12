"""
MASDS 60-Second Windowed Offline Inference Script (Section 4.3 & Section 4.5.3).
Processes 16-kHz mono WAV recordings in non-overlapping 60-s windows (T=600 frames)
with state resets and no cross-window KV caching, exporting RTTM segments and interaction counts.
"""
import argparse
import struct
import wave
from pathlib import Path
import numpy as np
import torch
from masds import build_model, VARIANT_SPECS, postprocess_posteriors


def load_wav_16k(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        assert wf.getnchannels() == 1 and wf.getsampwidth() == 2 and wf.getframerate() == 16000
        raw = wf.readframes(wf.getnframes())
    return np.array(struct.unpack(f"<{len(raw) // 2}h", raw), dtype=np.float32) / 32768.0


@torch.no_grad()
def infer_recording(
    wav_path: Path,
    model: torch.nn.Module,
    device: torch.device,
    window_s: float = 60.0,
    theta_act: float = 0.5,
) -> list[tuple[int, float, float]]:
    from masds.frontend import extract_log_mel_features

    samples = load_wav_16k(wav_path)
    win_samples = int(window_s * 16000)
    all_segments = []
    model.eval()

    for w_idx, start_samp in enumerate(range(0, len(samples), win_samples)):
        chunk = samples[start_samp : start_samp + win_samples]
        if len(chunk) < 400:
            continue
        feats = extract_log_mel_features(torch.from_numpy(chunk).to(device)).unsqueeze(0)  # (1, T<=600, 1200)
        y_spk, _, _ = model(feats)
        probs = y_spk.squeeze(0).cpu().numpy()
        segs, _ = postprocess_posteriors(
            probs, frame_step_s=0.1, theta_act=theta_act, tau_gap_s=0.2, tau_min_s=0.1, window_offset_s=w_idx * window_s
        )
        all_segments.extend(segs)
    return all_segments


def main() -> None:
    ap = argparse.ArgumentParser(description="Run 60-s windowed MASDS inference on a 16-kHz mono WAV.")
    ap.add_argument("--wav", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--variant", type=str, default="masds_s2", choices=list(VARIANT_SPECS.keys()))
    ap.add_argument("--out_rttm", type=Path, required=True)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(args.variant).to(device)
    state = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(state.get("model_state_dict", state))
    segs = infer_recording(args.wav, model, device)

    args.out_rttm.parent.mkdir(parents=True, exist_ok=True)
    rec_id = args.wav.stem
    with open(args.out_rttm, "w", encoding="utf-8") as f:
        for slot, t0, t1 in segs:
            f.write(f"SPEAKER {rec_id} 1 {t0:.1f} {t1 - t0:.1f} <NA> <NA> spk_{slot} <NA> <NA>\n")
    print(f"Wrote {len(segs)} segments to {args.out_rttm}")


if __name__ == "__main__":
    main()

"""
Offline acoustic frontend matching Table 5 of MASDS:
- 16 kHz, 16-bit mono waveform
- 80-dim log-Mel filterbank, 25 ms Hann window (400 samples), 10 ms frame shift (160 samples)
- Centered frame splicing of 15 frames (+/- 7, introducing 70 ms acoustic look-ahead)
- Subsampling by factor 10 (Delta t = 100 ms), yielding 1200-dim spliced vectors
- Utterance-level cepstral mean and variance normalization (CMVN)
"""
import math
import torch
import torch.nn.functional as F


def _hz_to_mel(hz: float) -> float:
    return 2595.0 * math.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: float) -> float:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def build_mel_filterbank(
    sr: int = 16000, n_fft: int = 512, n_mels: int = 80, f_min: float = 0.0, f_max: float = 8000.0
) -> torch.Tensor:
    mel_min = _hz_to_mel(f_min)
    mel_max = _hz_to_mel(f_max)
    mels = torch.linspace(mel_min, mel_max, n_mels + 2)
    hz = torch.tensor([_mel_to_hz(float(m)) for m in mels])
    bins = torch.floor((n_fft + 1) * hz / sr).long()
    fb = torch.zeros(n_mels, n_fft // 2 + 1)
    for m in range(1, n_mels + 1):
        left, center, right = int(bins[m - 1]), int(bins[m]), int(bins[m + 1])
        if center > left:
            fb[m - 1, left:center] = torch.linspace(0.0, 1.0, center - left + 1)[:-1]
        if right > center:
            fb[m - 1, center:right] = torch.linspace(1.0, 0.0, right - center + 1)[:-1]
    return fb


def extract_log_mel_features(
    waveform: torch.Tensor,
    sr: int = 16000,
    n_mels: int = 80,
    win_ms: int = 25,
    hop_ms: int = 10,
    context_radius: int = 7,
    subsample: int = 10,
) -> torch.Tensor:
    """
    Args:
        waveform: Tensor of shape (T_samples,) or (B, T_samples) at 16 kHz.
    Returns:
        Spliced and CMVN-normalized features of shape (B, T_100ms, 15 * n_mels).
    """
    squeeze = waveform.ndim == 1
    if squeeze:
        waveform = waveform.unsqueeze(0)

    win_len = int(sr * win_ms / 1000)   # 400
    hop_len = int(sr * hop_ms / 1000)   # 160
    n_fft = 512
    window = torch.hann_window(win_len, device=waveform.device, dtype=waveform.dtype)
    spec = torch.stft(
        waveform,
        n_fft=n_fft,
        hop_length=hop_len,
        win_length=win_len,
        window=window,
        center=True,
        return_complex=True,
    )
    power = spec.abs().pow(2.0)  # (B, n_fft//2 + 1, T_10ms)
    fb = build_mel_filterbank(sr, n_fft, n_mels).to(waveform.device, waveform.dtype)
    mel = torch.matmul(fb, power).clamp_min(1e-10).log()  # (B, n_mels, T_10ms)
    mel = mel.transpose(1, 2)  # (B, T_10ms, n_mels)

    # Utterance-level CMVN (offline operation)
    mean = mel.mean(dim=1, keepdim=True)
    std = mel.std(dim=1, keepdim=True).clamp_min(1e-6)
    mel = (mel - mean) / std

    # Centered splice (+/- 7 frames => 15 frames)
    B, T, F_dim = mel.shape
    padded = F.pad(mel.transpose(1, 2), (context_radius, context_radius), mode="replicate").transpose(1, 2)
    frames = [padded[:, offset : offset + T, :] for offset in range(2 * context_radius + 1)]
    spliced = torch.cat(frames, dim=-1)  # (B, T_10ms, 15 * n_mels)

    # Subsample by 10 (Delta t = 100 ms)
    subsampled = spliced[:, ::subsample, :]
    return subsampled.squeeze(0) if squeeze else subsampled

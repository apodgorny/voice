import torch
import torchaudio

def load_mel(path, n_mels=80):
    """Load .wav and return normalized mel spectrogram [1, n_mels, T]."""
    wav, sr = torchaudio.load(path)
    mel_spec = torchaudio.transforms.MelSpectrogram(
        sample_rate=sr,
        n_mels=n_mels,
        normalized=True
    )(wav)
    mel_spec = torch.log(mel_spec + 1e-6)
    return mel_spec

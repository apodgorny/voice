# voice/stage3/model.py
import torch
import torchaudio
import soundfile as sf


def mel_to_audio(mel, out_path='output.wav', sample_rate=22050, device=None):
	if device is None:
		device = 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'
	device = torch.device(device)

	# --- ensure correct shape ---
	if mel.ndim == 3:        # [B, 80, T]
		mel = mel[0]
	elif mel.ndim == 4:      # [B, 1, 80, T]
		mel = mel[0, 0]
	elif mel.ndim != 2:
		raise ValueError(f'Unexpected mel shape: {mel.shape}')

	# --- normalize mel to [-1, 1] ---
	mel = mel.to(torch.float32)
	mel = mel - mel.min()
	mel = mel / (mel.max() + 1e-6)
	mel = mel * 2 - 1
	mel = mel.to(device)

	print('🎧 Using torchaudio WaveRNN vocoder...')
	bundle = torchaudio.pipelines.TACOTRON2_WAVERNN_PHONE_LJSPEECH
	vocoder = bundle.get_vocoder().to(device)
	vocoder.eval()

	with torch.no_grad():
		waveform, _ = vocoder.infer(mel.unsqueeze(0))

	sf.write(out_path, waveform.squeeze().cpu().numpy(), sample_rate)
	print(f'✅ Audio written to {out_path}')

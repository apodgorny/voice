import torch
import torchaudio
from pathlib import Path
from stage1.model import EmotionSpace
from stage2.model import EmotionToMelSeq
from stage3.hifigan_infer import mel_to_audio
from text_encoder import TextEncoder


# ---------- CONFIG ----------
device = (
	'mps' if torch.backends.mps.is_available()
	else 'cuda' if torch.cuda.is_available()
	else 'cpu'
)
print('🧠 Device:', device)

EMOTIONS = {
	'neutral':   [0.0, 0.5, 0.5, 0.5, 0.5],
	'happy':     [0.9, 0.8, 0.7, 0.9, 0.8],
	'sad':       [-0.8, 0.2, 0.1, 0.2, 0.3],
	'anger':     [0.9, 0.8, 0.8, 0.9, 0.9],
	'excitement':[0.8, 0.9, 0.7, 0.9, 0.8],
	'sarcasm':   [0.2, 0.6, 0.7, 0.4, 0.6],
}

# ---------- LOAD MODELS ----------
print('🧩 Loading EmotionSpace...')
space_ckpt = torch.load('stage1/emotion_core.pt', map_location=device)
space = EmotionSpace()
space.load_state_dict(space_ckpt['space'])
space.to(device).eval()

print('🎛️ Loading EmotionToMelSeq...')
mel_model = EmotionToMelSeq()
mel_model.conv = torch.nn.Sequential(
	torch.nn.Conv1d(512, 80, 1),
	torch.nn.BatchNorm1d(80),
	torch.nn.Sigmoid()
)
mel_model.load_state_dict(torch.load('stage2/emotion_to_mel.pt', map_location=device))
mel_model.to(device).eval()

text_encoder = TextEncoder(device)

# ---------- INPUT ----------
import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--emotion', type=str, default='neutral', help='Emotion name')
parser.add_argument('--text', type=str, default='Привет, Александр!', help='Input text')
parser.add_argument('--out', type=str, default='output.wav', help='Output file')
args = parser.parse_args()

emo_name = args.emotion.lower()
if emo_name not in EMOTIONS:
	raise ValueError(f'Unknown emotion `{emo_name}`; choose from {list(EMOTIONS.keys())}')

emo_vec = torch.tensor([EMOTIONS[emo_name]], dtype=torch.float32).to(device)
emo_emb = space(emo_vec)

# ---------- TEXT ENCODING ----------
print('📖 Text:', args.text)
text_seq = text_encoder.encode(args.text).unsqueeze(0).to(device)
print('🔤 Shape:', tuple(text_seq.shape))

# ---------- MEL GENERATION ----------
with torch.no_grad():
	mel_pred = mel_model(text_seq, emo_emb)
	if mel_pred.dim() == 3:
		mel_pred = mel_pred.unsqueeze(1)
	mel_pred = torch.sigmoid(mel_pred)           # ensure [0,1]
	mel_pred = mel_pred.squeeze(1)               # [1,80,T]

# denormalize back to dB scale [-11, 2]
mel_db = mel_pred * 13 - 11
print('📊 Mel:', tuple(mel_db.shape), mel_db.min().item(), mel_db.max().item())

# ---------- AUDIO SYNTH ----------
out_path = Path(args.out)
mel_to_audio(mel_db, out_path=out_path)
print(f'✅ Done. Audio saved to {out_path.resolve()}')

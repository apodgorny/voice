# /Users/alexander/my/voice/stage2/train.py

import os
import json
import torch
import torch.nn.functional as F
from torch import optim
from tqdm import tqdm

from stage2.model import EmotionToMelSeq
from stage1.model import EmotionSpace
from stage2.text_encoder import TextEncoder
from stage2.utils import load_mel

SAMPLES_PATH = 'samples/samples.json'
DEVICE = 'mps' if torch.backends.mps.is_available() else 'cpu'
EPOCHS = 400
LR = 1e-4
MODEL_PATH = 'stage2/model.pt'

def load_samples(path):
	with open(path, 'r', encoding='utf-8') as f:
		data = json.load(f)
	samples = []
	for s in data:
		mel = load_mel(s['mel'])
		samples.append({
			'name': s.get('name', 'unknown'),
			'text': s['text'],
			'mel': mel
		})
	return samples

def train_step(model, opt, space, text_encoder, name, text, mel_target, device):
	model.train()
	opt.zero_grad()

	with torch.no_grad():
		text_vec = text_encoder(text).to(device)
		emotion_vec = space.sample().to(device)
		mel_target = mel_target.to(device)

	pred = model(text_vec, emotion_vec)

	min_len = min(pred.shape[2], mel_target.shape[2])
	if pred.shape[2] != mel_target.shape[2]:
		print(f'⚠️ Length mismatch for {name}: pred={pred.shape[2]}, target={mel_target.shape[2]} → cut to {min_len}')

	pred = pred[:, :, :min_len]
	mel_target = mel_target[:, :, :min_len]

	loss = F.l1_loss(pred, mel_target) + 0.1 * F.mse_loss(pred, mel_target)
	loss.backward()
	opt.step()

	return loss.item()

def train_epochs(samples, model, opt, space, text_encoder, device, epochs=EPOCHS):
	for epoch in range(epochs):
		loss_total = 0.0
		for sample in tqdm(samples, desc=f'Epoch {epoch:04d}'):
			name, text, mel = sample['name'], sample['text'], sample['mel']
			loss_total += train_step(model, opt, space, text_encoder, name, text, mel, device)
		avg_loss = loss_total / len(samples)
		print(f'Epoch {epoch:04d} | Loss {avg_loss:.6f}')
		torch.save(model.state_dict(), MODEL_PATH)

def main():
	print('⚡️ Training...')
	device = torch.device(DEVICE)
	samples = load_samples(SAMPLES_PATH)
	print(f'Loaded {len(samples)} samples')

	mel_model = EmotionToMelSeq().to(device)
	space = EmotionSpace()
	text_encoder = TextEncoder()
	opt = optim.Adam(mel_model.parameters(), lr=LR)

	checkpoint = torch.load('stage1/model.pt', map_location=device)
	space.load_state_dict(checkpoint['space'])
	space.eval()

	train_epochs(samples, mel_model, opt, space, text_encoder, device, epochs=EPOCHS)
	print('✅ Stage2 model saved to', MODEL_PATH)

if __name__ == '__main__':
	main()

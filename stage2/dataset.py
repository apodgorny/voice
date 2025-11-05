import torch
from torch.utils.data import Dataset
from stage2.utils import load_mel, normalize_mel
import numpy as np

class EmotionMelDataset(Dataset):
	def __init__(self, items, time_steps=200):
		self.items = items
		self.time_steps = time_steps

	def __len__(self):
		return len(self.items)

	def __getitem__(self, i):
		it = self.items[i]
		text_emb = torch.tensor(it['text_emb'], dtype=torch.float32)     # [T_text, 256]
		emotion_vec = torch.tensor(it['emotion_vec'], dtype=torch.float32)  # [64] или [1,64]

		# --- mel: [T_mel, 80] → [80, T_mel]
		mel = load_mel(it['path'])
		mel = normalize_mel(mel)
		mel = torch.tensor(mel.T, dtype=torch.float32)  # [80, T_mel]

		# --- выравнивание по time_steps ---
		T = mel.shape[1]
		if T >= self.time_steps:
			mel = mel[:, :self.time_steps]
		else:
			pad = self.time_steps - T
			mel = torch.cat([mel, torch.zeros(80, pad)], dim=1)

		# --- батчевые размерности ---
		# text_emb → [1, T_text, 256]
		# mel → [1, 80, time_steps]
		return text_emb, emotion_vec, mel

import torch
from torch import nn

class EmotionToMelSeq(nn.Module):
	def __init__(self, text_dim=256, emotion_dim=64, hidden_dim=512, mel_bins=80, upsample_factor=8):
		super().__init__()
		self.text_proj = nn.Linear(text_dim, hidden_dim)
		self.emo_proj = nn.Linear(emotion_dim, hidden_dim)

		self.gru = nn.GRU(
			input_size=hidden_dim * 2,
			hidden_size=hidden_dim,
			num_layers=2,
			batch_first=True,
			bidirectional=True
		)

		# улучшенный апсемплинг (увеличен kernel и stride)
		self.upsample = nn.Sequential(
			nn.ConvTranspose1d(hidden_dim * 2, hidden_dim, kernel_size=upsample_factor * 2, stride=upsample_factor),
			nn.ReLU(),
			nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=2),
			nn.ReLU(),
		)

		self.conv = nn.Sequential(
			nn.Conv1d(hidden_dim, 512, kernel_size=5, padding=2),
			nn.BatchNorm1d(512),
			nn.ReLU(),
			nn.Conv1d(512, mel_bins, kernel_size=5, padding=2),
			nn.Sigmoid()
		)

	def forward(self, text_seq, emo_emb):
		"""
		text_seq: [B, T, text_dim]
		emo_emb:  [B, emotion_dim] или [B, 1, emotion_dim]
		Возвращает: [B, 1, mel_bins, T_out]
		"""
		B, T, _ = text_seq.shape

		# --- гарантируем правильную размерность эмоции ---
		if emo_emb.dim() == 2:
			emo_emb = emo_emb.unsqueeze(1)  # → [B, 1, emotion_dim]

		# --- преобразования ---
		text_h = self.text_proj(text_seq)              # [B, T, hidden]
		emo_h = self.emo_proj(emo_emb).expand(-1, T, -1)  # [B, T, hidden]
		x = torch.cat([text_h, emo_h], dim=-1)         # [B, T, hidden*2]

		# --- временная обработка ---
		x, _ = self.gru(x)                             # [B, T, hidden*2]
		x = x.transpose(1, 2)                          # [B, C, T]
		x = self.upsample(x)                           # [B, hidden, T_up]
		x = self.conv(x)                               # [B, mel_bins, T_up]

		return x.unsqueeze(1)                          # [B, 1, mel_bins, T_up]


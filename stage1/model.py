import torch
import torch.nn as nn

class EmotionSpace(nn.Module):
	def __init__(self, in_dims=5, out_dims=64):
		super().__init__()
		self.encoder = nn.Sequential(
			nn.Linear(in_dims, 32),
			nn.Tanh(),
			nn.Linear(32, out_dims),
			nn.LayerNorm(out_dims)
		)

	def forward(self, vec):
		return self.encoder(vec)

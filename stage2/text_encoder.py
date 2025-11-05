import torch
from phonemizer import phonemize

class TextEncoder:
	def __init__(self, device='cpu', lang='ru'):
		self.device = device
		self.lang = lang

	def encode(self, text: str):
		phonemes = phonemize(text, language=self.lang, backend='espeak')
		# простейшее one-hot кодирование символов фонем
		vocab = sorted(set(phonemes))
		vmap = {c: i for i, c in enumerate(vocab)}
		vecs = torch.zeros(len(phonemes), len(vocab))
		for t, ch in enumerate(phonemes):
			vecs[t, vmap[ch]] = 1.0
		# усредним до размера 256 (или обрежем)
		if vecs.shape[1] < 256:
			pad = torch.zeros(vecs.shape[0], 256 - vecs.shape[1])
			vecs = torch.cat([vecs, pad], dim=1)
		else:
			vecs = vecs[:, :256]
		return vecs.to(self.device)
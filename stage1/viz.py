# stage1/viz.py
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from sklearn.decomposition import PCA

from stage1.emotion_space import EmotionSpace
from stage1.model import EmotionCore


def main():
	checkpoint = torch.load('stage1/model.pt', map_location='cpu')

	space = EmotionSpace()
	decoder = EmotionCore()
	space.load_state_dict(checkpoint['space'])
	decoder.load_state_dict(checkpoint['decoder'])
	space.eval()

	emotions = {
		'sad': torch.tensor([-0.8, 0.2, 0.1, 0.2, 0.3]),
		'neutral': torch.tensor([0.0, 0.5, 0.5, 0.5, 0.5]),
		'happy': torch.tensor([0.9, 0.8, 0.7, 0.9, 0.8]),
	}

	names = list(emotions.keys())
	vals = np.array([v[0].item() for v in emotions.values()])

	vecs = torch.stack([space(v.unsqueeze(0)).squeeze() for v in emotions.values()]).detach().numpy()
	pca = PCA(n_components=2)
	proj = pca.fit_transform(vecs)

	norm = plt.Normalize(vals.min(), vals.max())
	colors = cm.coolwarm(norm(vals))

	plt.figure(figsize=(6, 6))
	sc = plt.scatter(proj[:, 0], proj[:, 1], s=150, c=colors, edgecolor='k', linewidth=1.2)
	for i, name in enumerate(names):
		plt.text(proj[i, 0] + 0.1, proj[i, 1], name, fontsize=12, weight='bold')

	cbar = plt.colorbar(sc)
	cbar.set_label('Valence (pleasantness)', rotation=270, labelpad=15)

	plt.title('EmotionSpace PCA Projection with Valence Gradient')
	plt.xlabel('PCA 1')
	plt.ylabel('PCA 2')
	plt.grid(True, alpha=0.3)
	plt.tight_layout()

	n_steps = 20
	names_seq = ['sad', 'neutral', 'happy']
	vals_seq = [emotions[n] for n in names_seq]

	interp = []
	for i in range(len(vals_seq) - 1):
		v0, v1 = vals_seq[i], vals_seq[i + 1]
		for t in torch.linspace(0, 1, n_steps):
			interp.append((1 - t) * v0 + t * v1)
	interp = torch.stack(interp)

	interp_emb = torch.stack([space(v.unsqueeze(0)).squeeze() for v in interp]).detach().numpy()
	interp_proj = pca.transform(interp_emb)

	interp_vals = interp[:, 0].numpy()
	plt.plot(interp_proj[:, 0], interp_proj[:, 1], color='gray', lw=2, alpha=0.7, zorder=0)
	plt.scatter(interp_proj[:, 0], interp_proj[:, 1],
				c=cm.coolwarm(norm(interp_vals)), s=20, alpha=0.6, zorder=0)

	plt.show()


if __name__ == '__main__':
	main()

# stage1/train.py
import torch
import torch.nn as nn
import torch.optim as optim
from stage1.model import EmotionSpace
from stage1.model import EmotionCore

data = [
	[-0.8, 0.2, 0.1, 0.2, 0.3, 0.25, 0.10, 0.4, 0.3, 0.8],  # sad
	[0.0, 0.5, 0.5, 0.5, 0.5, 0.50, 0.20, 0.5, 0.5, 0.5],   # neutral
	[0.9, 0.8, 0.7, 0.9, 0.8, 0.80, 0.40, 0.7, 0.8, 0.2],   # happy
]

x = torch.tensor([d[:5] for d in data], dtype=torch.float32)
y = torch.tensor([d[5:] for d in data], dtype=torch.float32)

space = EmotionSpace(in_dims=5, out_dims=64)
decoder = EmotionCore(in_dims=64, out_dims=5)

optimizer = optim.Adam(list(space.parameters()) + list(decoder.parameters()), lr=1e-3)
loss_fn = nn.MSELoss()

EPOCHS = 2000
for epoch in range(EPOCHS):
	optimizer.zero_grad()
	emb = space(x)
	pred = decoder(emb)
	loss = loss_fn(pred, y[:, :5])
	loss.backward()
	optimizer.step()
	if epoch % 200 == 0:
		print(f'Epoch {epoch:04d} | Loss: {loss.item():.6f}')

torch.save({
	'space': space.state_dict(),
	'decoder': decoder.state_dict(),
}, 'stage1/model.pt')
print('✅ Emotion core saved.')

print('\nPredictions after training:')
for i, name in enumerate(['sad', 'neutral', 'happy']):
	pred = decoder(space(x[i].unsqueeze(0))).detach().numpy()[0]
	print(f'{name:8s}: {pred.round(3)}')

import torch
from stage1.model import EmotionSpace
from stage2.emotion_to_mel import EmotionToMel
from stage3.hifigan_infer import mel_to_audio

# загрузка Stage 1 и Stage 2
space_ckpt = torch.load('../stage1/emotion_core.pt')
mel_ckpt = torch.load('../stage2/emotion_to_mel.pt')

space = EmotionSpace()
space.load_state_dict(space_ckpt['space'])
space.eval()

mel_model = EmotionToMel()
mel_model.load_state_dict(mel_ckpt)
mel_model.eval()

# пример: генерируем “excited”
emo_vec = torch.tensor([0.8, 0.9, 0.7, 0.9, 0.8]).unsqueeze(0)
emo_emb = space(emo_vec)
text_emb = torch.randn(1, 256)


mel = mel_model(text_emb, emo_emb)

# растянем один кадр во времени
mel_long = mel.repeat(1, 1, 200)   # 200 "тактов" одного и того же мел-кадра
# mel: [1, 80]  →  сделаем [1, 80, 200]
mel_long = mel.unsqueeze(-1).repeat(1, 1, 200)
print('mel shape for vocoder:', mel_long.shape)  # должно быть [1, 80, 200]
mel_to_audio(mel_long)

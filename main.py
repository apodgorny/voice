import numpy as np
from bark import SAMPLE_RATE, generate_audio, preload_models
from scipy.io.wavfile import write

# 1️⃣ Загружаем модель (первый раз — может занять пару минут)
preload_models()

# -----------------------------
# 2️⃣ Эмоциональный вектор
# val = "valence" (положительность)
# aro = "arousal" (возбуждение)
# dom = "dominance" (властность)
# ene = "energy" (доп. сила)
# -----------------------------
emotion_vec = dict(val=-0.6, aro=0.9, dom=0.8, ene=0.7)  # пример злого голоса

# 3️⃣ Функция для перевода вектора в Bark-теги
def emotion_to_tags(val, aro, dom, ene):
    tags = []

    # Основное настроение
    if val < -0.3:
        tags.append("[angry]" if dom > 0.5 else "[sad]")
    elif val > 0.3:
        tags.append("[happy]" if aro > 0.5 else "[calm]")
    else:
        tags.append("[neutral]")

    # Энергия и возбуждение
    if aro > 0.7 or ene > 0.7:
        tags.append("[fast][loud]")
    elif aro < 0.3:
        tags.append("[slow][soft]")

    # Доминирование
    if dom > 0.7:
        tags.append("[strong]")
    elif dom < 0.3:
        tags.append("[weak]")

    return "".join(tags)

# 4️⃣ Генерируем prompt
tags = emotion_to_tags(**emotion_vec)
text = "Ты серьезно думаешь, что можешь это сделать без меня?!"
prompt = f"{tags} {text}"
print("🎭 Bark prompt:", prompt)

# 5️⃣ Генерируем аудио
audio_array = generate_audio(prompt)

# 6️⃣ Сохраняем
write("angry_voice.wav", SAMPLE_RATE, audio_array)
print("✅ Сохранено: angry_voice.wav")

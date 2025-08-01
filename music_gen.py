import torch
from transformers import MusicgenForConditionalGeneration, MusicgenProcessor
from scipy.io.wavfile import write as write_wav
import os

# Load model and processor
model = MusicgenForConditionalGeneration.from_pretrained("facebook/musicgen-small")
processor = MusicgenProcessor.from_pretrained("facebook/musicgen-small")

# Prompt (change as needed)
prompt = input("Enter a mood or genre (e.g., relaxing jazz, energetic EDM): ")

# Generate audio
inputs = processor(text=[prompt], return_tensors="pt")
audio_values = model.generate(**inputs, do_sample=True, guidance_scale=3.0, max_new_tokens=256)

# Save output
output_path = "generated_music.wav"
sampling_rate = model.config.audio_encoder.sampling_rate
audio_array = audio_values[0, 0].cpu().numpy()
write_wav(output_path, sampling_rate, audio_array)

print(f"🎵 Music generated and saved to: {output_path}")

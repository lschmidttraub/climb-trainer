import os
from dotenv import load_dotenv
from transformers import AutoConfig, AutoModelForMaskedLM

load_dotenv()

model = AutoModelForMaskedLM.from_pretrained(
    "answerdotai/ModernBERT-base", device_map="meta"
)

print(model.num_parameters())

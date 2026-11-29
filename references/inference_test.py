#!/usr/bin/env python3

import os
import torch
import torchaudio
from zipa.zipa_ctc_inference import initialize_model

MODEL_DIR = os.getenv("ZIPA_CR_LARGE_DIR")

# specify the path to model weights and tokenizers
model_path = f"{MODEL_DIR}/zipa_large_crctc_500000_avg10.pth"
bpe_model_path = "ipa_simplified/unigram_127.model"

# initialize model
model = initialize_model(model_path, bpe_model_path)

# Generate a dummy audio batch (3 samples of 2 seconds of silence)
# You can pass a list of audio arrays with any length.
# Batching, padding, and unpadding will be handled by the code.
sample_rate = 16000
dummy_audio = [torch.zeros(int(sample_rate * 2)),
               torch.zeros(int(sample_rate * 2)),
               torch.zeros(int(sample_rate * 2))]

# Run inference
output = model.inference(dummy_audio)
print("Predicted transcript:", output) # A list of predicted phone sequence.

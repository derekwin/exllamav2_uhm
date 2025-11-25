from modelscope import snapshot_download
import os

os.makedirs("models", exist_ok=True)
os.makedirs("loras", exist_ok=True)

model_id = "shakechen/Llama-2-7b-hf" 
snapshot_download(model_id, cache_dir="models/Llama-2-7b")

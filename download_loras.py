from modelscope import snapshot_download
import os

os.makedirs("models", exist_ok=True)
os.makedirs("loras", exist_ok=True)

lora_list = {
    "toxicqa":   "Undi95/toxicqa-Llama2-7B-lora",
}

for name, repo in lora_list.items():
    target = os.path.join("loras", name)
    try:
        snapshot_download(repo, cache_dir=target)
        print(f"✅ Downloaded {name} → {target}")
    except Exception as e:
        print(f"⚠️ Skip {name}: {e}")

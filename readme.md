# env setup
```
git clone https://github.com/derekwin/exllamav2.git
pip install -r exllamav2/requirement.txt

pip uninstall -y torch torchvision torchaudio flash-attn triton
pip install torch==2.8.0+cu126 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
pip install flash-attn==2.8.3 --no-build-isolation
```

# prepare models
```
python download_llama2_7B.py
python download_loras.py
```

# test
```
cd exllamav2 && pip install . && cd -

CUDA_VISIBLE_DEVICES=6 python inference_lora.py > out.log 2>&1

pkill -9 -u $(whoami) -f inference
```
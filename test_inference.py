import torch, time
from exllamav2 import ExLlamaV2, ExLlamaV2Config, ExLlamaV2Cache, ExLlamaV2Tokenizer
from exllamav2.generator import ExLlamaV2DynamicGenerator, ExLlamaV2Sampler

# ============================================================
# 基础配置
# ============================================================
model_dir = "./models/Llama-2-7b/5.0bpw"
max_new_tokens = 100
device = "cuda"

torch.cuda.set_device(0)
torch.cuda.empty_cache()

print(f"Loading: {model_dir}")
config = ExLlamaV2Config(model_dir)
config.arch_compat_overrides()
model = ExLlamaV2(config)
cache = ExLlamaV2Cache(model, max_seq_len=2048, lazy=True)
model.load_autosplit(cache, progress=True)
tokenizer = ExLlamaV2Tokenizer(config)
generator = ExLlamaV2DynamicGenerator(model=model, cache=cache, tokenizer=tokenizer)

# ============================================================
# 测试 prompt（纯自然语言）
# ============================================================
prompt = "Explain why the Earth is not flat using analogies with spaghetti and meatballs."

# ============================================================
# 测量 TTFT（首字延迟）与总推理时间
# ============================================================
start_total = time.time()
first_token_time = None

def stream_callback(token_idx, token, text):
    global first_token_time
    if first_token_time is None:
        first_token_time = time.time()
        print(f"\n[首字出现] after {first_token_time - start_total:.3f}s")
    # 输出前几个 token 看看生成情况
    if token_idx < 20:
        print(tokenizer.decode([token]), end="", flush=True)

settings = ExLlamaV2Sampler.Settings()
settings.temperature = 0.7
settings.top_p = 0.9

output = generator.generate(
    prompt=prompt,
    max_new_tokens=max_new_tokens,
    add_bos=True,
    stop_conditions=[tokenizer.eos_token_id],
    gen_settings=settings,
    stream_callback=stream_callback,
)
print(output)

torch.cuda.synchronize()
total_time = time.time() - start_total
ttft = first_token_time - start_total if first_token_time else total_time

print("\n\n============================================")
print(f"✅ TTFT (首字延迟): {ttft:.3f} s")
print(f"✅ Total latency:  {total_time:.3f} s")
print("============================================\n")

print("Generated text preview:\n")
print(output[:500])

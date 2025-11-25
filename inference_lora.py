import torch, random, time, matplotlib.pyplot as plt
from exllamav2 import ExLlamaV2, ExLlamaV2Config, ExLlamaV2Cache, ExLlamaV2Tokenizer, ExLlamaV2Lora
from exllamav2.generator import ExLlamaV2DynamicGenerator, ExLlamaV2Sampler
from exllamav2.compat import init_uhm_runtime

init_uhm_runtime(
    gpu_id=0, rank=1, world_size=2,
    cache_capacity=2000,
    prefetch_count=0)
# 0 with manual prefetch

import random
import torch

random.seed(2025)
torch.manual_seed(2025)

# ============================================================
# 基础配置
# ============================================================
model_dir = "./models/Llama-2-7b/5.0bpw"
lora_dir = "loras/toxicqa/Undi95/toxicqa-Llama2-7B-lora"
num_loras = 8             # 加载多少个 LoRA
num_steps = 50            # 一共访问多少次
max_new_tokens = 2048     # 每次生成多少 token
device = "cuda"

torch.cuda.set_device(0)
torch.cuda.empty_cache()

# ============================================================
# 模型加载
# ============================================================
print(f"Loading: {model_dir}")
config = ExLlamaV2Config(model_dir)
config.arch_compat_overrides()
model = ExLlamaV2(config)
cache = ExLlamaV2Cache(model, max_seq_len=2048, lazy=True)
model.load_autosplit(cache, progress=True)
tokenizer = ExLlamaV2Tokenizer(config)
generator = ExLlamaV2DynamicGenerator(model=model, cache=cache, tokenizer=tokenizer)

# ============================================================
# 工具函数
# ============================================================
def show_mem(tag=""):
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    allocated = torch.cuda.memory_allocated()
    used = total - free
    used_ratio = used / total * 100

    print(
        f"[{tag}] GPU: allocated={allocated/1024/1024:.1f}MB, "
        f"used={used/1024/1024:.1f}MB ({used_ratio:.1f}%), "
        f"free={free/1024/1024:.1f}MB, total={total/1024/1024:.1f}MB"
    )
    return used / 1024 / 1024, used_ratio

def run_inference(prompt, active_lora):
    """测量首字延迟 (TTFT) 和总推理延迟"""
    start_total = time.time()
    first_token_time = None

    generator.set_loras(active_lora)

    def stream_callback(token_idx, token, text):
        nonlocal first_token_time
        if first_token_time is None:
            first_token_time = time.time()

    settings = ExLlamaV2Sampler.Settings()
    settings.temperature = 0.7
    settings.top_p = 0.9

    out = generator.generate(
        prompt=prompt,
        max_new_tokens=max_new_tokens,
        add_bos=True,
        # stop_conditions=[tokenizer.eos_token_id],
        gen_settings=settings,
        stream_callback=stream_callback
    )

    torch.cuda.synchronize()
    total = time.time() - start_total
    ttft = first_token_time - start_total if first_token_time else total
    return out.strip()[:120], ttft, total

# ============================================================
# Prompt（Alpaca 格式）
# ============================================================
prompt = (
    "### Instruction:\nExplain why the Earth is not flat using spaghetti analogies.\n\n"
    "### Response:\n"
)

# ============================================================
# 预加载所有 LoRA
# ============================================================
loras = []
for i in range(num_loras):
    lora = ExLlamaV2Lora.from_directory(model, lora_dir)
    # TODO: runtime allocator at load lora model.
    loras.append(lora)
show_mem("After preload")

# ============================================================
#  Markov 转移矩阵构造
# ============================================================

p_self = 0.6      # 留在当前 LoRA 的概率
p_next = 0.3      # 跳到下一个 LoRA 的概率 (i -> (i+1) % num_loras)
# 剩余概率均匀给 "其它 LoRA"
p_rest = 1.0 - p_self - p_next

assert p_rest >= 0, "概率配置不合法，p_self + p_next 不能大于 1"

transition = []   # transition[i][j] = P(next = j | current = i)

for i in range(num_loras):
    row = [0.0 for _ in range(num_loras)]
    for j in range(num_loras):
        if j == i:
            row[j] = p_self
        elif j == (i + 1) % num_loras:
            row[j] = p_next
        else:
            row[j] = p_rest / (num_loras - 2)
    s = sum(row)
    row = [x / s for x in row]
    transition.append(row)

print("示例转移矩阵第一行（从 LoRA 0 出发）:", [f"{p:.3f}" for p in transition[0]])

def generate_markov_sequence(transition, num_steps, start_idx=0):
    """基于给定转移矩阵生成一个 Markov 访问序列"""
    seq = [start_idx]
    for _ in range(num_steps - 1):
        cur = seq[-1]
        probs = transition[cur]
        nxt = random.choices(range(len(probs)), weights=probs, k=1)[0]
        seq.append(nxt)
    return seq

start_lora_idx = num_loras-1
access_indices = generate_markov_sequence(transition, num_steps, start_lora_idx)

print("Markov 访问序列（前 30 步）:", access_indices[:30])
# [7, 7, 7, 7, 0, 0, 6, 6, 3, 3, 2, 3, 6, 5, 2, 1, 1, 2, 2, 2, 3, 6, 7, 7, 7, 4, 5, 5, 5, 5]
# [7, 7, 7, 7, 0, 0, 6, 6, 3, 3, 2, 3, 6, 5, 2, 1, 1, 2, 2, 2, 3, 6, 7, 7, 7, 4, 5, 5, 5, 5]

torch.cuda.reset_peak_memory_stats()
mem_used_log, mem_ratio_log, step_idx, ttft_log, total_log = [], [], [], [], []

# 配合预pin，做预unpin
# import uhm_tensor as ut
# for lora in loras:
#     for t in lora.tensors.values():
#         try:
#             ut.unpin(t)
#         except Exception:
#             pass
# show_mem("After preload & unpin")

# 主测试循环
for step in range(num_steps):
    lora_idx = access_indices[step]
    active_lora = loras[lora_idx]

    if step + 1 < num_steps:
        next_idx = access_indices[step + 1]
        if next_idx != lora_idx:
            next_lora = loras[next_idx]
            ut.fetch_async(list(next_lora.tensors.values()))

    output, ttft, total = run_inference(prompt, active_lora)
    used_mb, used_ratio = show_mem(f"Step {step+1}")

    # 记录指标
    mem_used_log.append(used_mb)
    mem_ratio_log.append(used_ratio)
    ttft_log.append(ttft)
    total_log.append(total)
    step_idx.append(step + 1)

    print(f"→ Step {step+1}: TTFT={ttft:.3f}s, Total={total:.3f}s | Output: {output}\n")

# ============================================================
# 汇总与清理
# ============================================================
peak = torch.cuda.max_memory_allocated() / 1024 / 1024
print(f"\n🚀 Peak GPU allocated: {peak:.1f} MB")

generator.set_loras(None)
del loras
torch.cuda.empty_cache()
show_mem("After cleanup")


# 数据
import csv

csv_path = "results_markov_lora.csv"

with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)

    writer.writerow([
        "step",
        "lora_index",
        "memory_used_MB",
        "memory_used_ratio",
        "TTFT_seconds",
        "Total_latency_seconds"
    ])

    for i in range(num_steps):
        writer.writerow([
            step_idx[i],
            access_indices[i],
            mem_used_log[i],
            mem_ratio_log[i],
            ttft_log[i],
            total_log[i]
        ])

print(f"📄 CSV 数据已保存到: {csv_path}")

# ============================================================
# 绘制曲线
# ============================================================
plt.figure(figsize=(8, 5))

# 显存使用率变化
plt.subplot(2, 1, 1)
plt.plot(step_idx, mem_ratio_log, marker='o', color='seagreen')
plt.title("GPU memory usage (%) under non-uniform LoRA access")
plt.ylabel("Used memory (%)")
plt.ylim(0, 30)
plt.grid(True, linestyle='--', alpha=0.6)

# 推理延迟
plt.subplot(2, 1, 2)
plt.plot(step_idx, ttft_log, marker='o', color='orange', label='TTFT')
plt.plot(step_idx, total_log, marker='o', color='crimson', label='Total')
plt.title("Inference Latency (TTFT vs Total)")
plt.xlabel("Access step")
plt.ylabel("Seconds")
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()
plt.savefig("vram_latency_ratio.png", dpi=150)
print("\n📊 图像已保存到 ./vram_latency_ratio.png")

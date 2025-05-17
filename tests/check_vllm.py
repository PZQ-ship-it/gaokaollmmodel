from vllm import LLM, SamplingParams
import torch
import os

# 设置PyTorch内存配置
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

# 清空缓存
torch.cuda.empty_cache()

prompts = [
    "Mexico is famous for ",
    "The largest country in the world is ",
]

sampling_params = SamplingParams(temperature=0.8, top_p=0.95)

# 将bfloat16改为half(float16)
llm = LLM(
    model="facebook/opt-125m",
    gpu_memory_utilization=0.8,
    max_num_batched_tokens=2048,
    max_num_seqs=8,
    quantization="bitsandbytes",
    dtype="half",          # 改用float16/half代替bfloat16
    swap_space=16
)

responses = llm.generate(prompts, sampling_params)

for response in responses:
    print(f"Prompt: {response.prompt}")
    print(f"Response: {response.outputs[0].text}")
    print("-" * 50)
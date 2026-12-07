from transformers import AutoConfig

MODELS = [
    "Qwen/Qwen3-0.6B-Base",
    "Qwen/Qwen3-1.7B-Base",
    "Qwen/Qwen3-4B-Base",
    "meta-llama/Llama-3.2-1B",
    "meta-llama/Llama-3.2-3B",
    "Qwen/Qwen2.5-Math-1.5B",
    "facebook/layerskip-llama3.2-1B",
]

for model in MODELS: 
    cfg = AutoConfig.from_pretrained(model)
    print(f"Model {model} | Hidden Layers {cfg.num_hidden_layers} | Hidden Dimension {cfg.hidden_size}")
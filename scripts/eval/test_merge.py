import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_PATH = r"D:\毕业设计\AIM\models\DARE_TA_AIM_0.1\Qwen2.5-1.5B-DARE-TA-AIM-math-instruct-coder"

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
)
model.eval()

prompts = [
    "Write a Python function that checks whether a number is prime.",
    "Solve this math problem step by step: If 3x + 5 = 20, what is x?",
    "Explain the difference between TCP and UDP in simple terms.",
    "Translate this into Chinese: Deep learning models can be merged in parameter space.",
]

for i, prompt in enumerate(prompts, 1):
    print(f"\n=== Test {i} ===")
    print("Prompt:", prompt)

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=200,
            do_sample=False,
            temperature=1.0,
            pad_token_id=tokenizer.eos_token_id,
        )

    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print("Output:\n", text)
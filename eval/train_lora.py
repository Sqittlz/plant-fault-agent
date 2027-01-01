"""LoRA fine-tune on data/train_hard.jsonl (needs a GPU)."""
import json, random, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model
from score import BASE_MODEL, SYSTEM
from rag import retrieve

torch.manual_seed(0)

tok = AutoTokenizer.from_pretrained(BASE_MODEL)
model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.float16).cuda()
model = get_peft_model(model, LoraConfig(
    r=8, lora_alpha=16, lora_dropout=0.05, task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
params = [p for p in model.parameters() if p.requires_grad]
for p in params:
    p.data = p.data.float()

cases = [json.loads(l) for l in open("data/train_hard.jsonl")]
random.Random(0).shuffle(cases)
opt = torch.optim.AdamW(params, lr=2e-4)
scaler = torch.amp.GradScaler("cuda")
model.train()

for i, c in enumerate(cases, 1):
    messages = [
        {"role": "system", "content": SYSTEM + "\nManual:\n" + retrieve(c["signals"])},
        {"role": "user", "content": json.dumps(c["signals"])}]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prompt = tok(text, add_special_tokens=False).input_ids
    answer = tok(c["label"] + "<|im_end|>", add_special_tokens=False).input_ids
    ids = torch.tensor([prompt + answer]).cuda()
    target = torch.tensor([[-100] * len(prompt) + answer]).cuda()
    with torch.autocast("cuda", dtype=torch.float16):
        loss = model(input_ids=ids, labels=target).loss
    scaler.scale(loss / 4).backward()
    if i % 4 == 0:
        scaler.step(opt)
        scaler.update()
        opt.zero_grad()
    if i % 100 == 0:
        print(f"{i}/{len(cases)} loss {loss.item():.4f}", flush=True)

model.save_pretrained("adapter")
model.merge_and_unload().save_pretrained("lora_out")
tok.save_pretrained("lora_out")

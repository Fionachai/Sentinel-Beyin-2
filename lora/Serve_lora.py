from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from peft import PeftModel
from pydantic import BaseModel
from fastapi import FastAPI

BASE_MODEL_NAME = r"C:\Sentinel\lora\TinyLlama-1.1B-Chat-v1.0"
FINETUNED_MODEL_PATH = r"C:\Sentinel\lora\tinyllama_finetuned"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_NAME,
    torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
    device_map="auto" if DEVICE == "cuda" else None
)

if DEVICE == "cpu":
    base_model = base_model.to("cpu")

model = PeftModel.from_pretrained(base_model, FINETUNED_MODEL_PATH)
model = model.merge_and_unload()
model.eval()

app = FastAPI(title="Sentinel LLM Service")

class QueryRequest(BaseModel):
    prompt: str
    max_length: int = 100
    temperature: float = 0.7
    top_p: float = 0.9

@app.get("/healthcheck")
async def healthcheck():
    return {"status": "ok", "device": DEVICE}

@app.post("/generate/")
async def generate_text(request: QueryRequest):
    formatted_prompt = (
        f"### Instruction:\n"
        f"You are an AI assistant specialized in providing educational information and guidance.\n"
        f"{request.prompt}\n\n"
        f"### Response:"
    )
    inputs = tokenizer(formatted_prompt, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=request.max_length,
            temperature=request.temperature,
            top_p=request.top_p,
            do_sample=True
        )
    generated_text = tokenizer.decode(output[0], skip_special_tokens=True)
    return {"response": generated_text, "device": DEVICE}
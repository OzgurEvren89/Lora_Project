from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch

def test_my_model():
    model_id = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    adapter_path = "./lora_finetuned_adapter"

    print("--- 1. Ana Model Yükleniyor (Bu biraz zaman alabilir)... ---")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    # CPU'da çalıştıracağımız için float32 kullanıyoruz
    base_model = AutoModelForCausalLM.from_pretrained(
        model_id, 
        torch_dtype=torch.float32,
        device_map="cpu"
    )

    print("--- 2. Senin Eğittiğin Adaptör (LoRA) Yükleniyor... ---")
    # Ana modelin üzerine senin eğittiğin katmanı giydiriyoruz
    model = PeftModel.from_pretrained(base_model, adapter_path)

    print("--- 3. Model Test Ediliyor... ---")
    # Alpaca formatında bir soru soruyoruz
    prompt = "Write a Python function to check if a number is prime."
    
    # Alpaca şablonuna uygun hale getirelim
    full_prompt = f"Instruction: {prompt}\nResponse:"
    
    inputs = tokenizer(full_prompt, return_tensors="pt")

    print("\n--- MODELİN CEVABI ---")
    with torch.no_grad():
        outputs = model.generate(
            **inputs, 
            max_new_tokens=150, 
            temperature=0.7, 
            do_sample=True
        )
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(response)

if __name__ == "__main__":
    test_my_model()
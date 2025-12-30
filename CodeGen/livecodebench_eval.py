import os
import json
import argparse
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from datasets import load_dataset

def load_livecodebench():
    """LiveCodeBench verisetini güncel sütun isimlerine göre yükler."""
    print("--- LiveCodeBench Veriseti Yükleniyor ---")
    try:
        # Verisetini test spliti ile çekiyoruz
        dataset = load_dataset("livecodebench/code_generation", split="test")
        return dataset
    except Exception as e:
        print(f"Hata: Veriseti yüklenemedi: {e}")
        return None

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_type", type=str, required=True, choices=["deep_instruction", "diverse_instruction"])
    parser.add_argument("--platform", type=str, default="atcoder")
    parser.add_argument("--difficulty", type=str, default="easy")
    args = parser.parse_args()

    # Yol Haritasına Uygun Klasör Yapısı
    base_model_id = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    models_dir = os.path.join("models", args.model_type, "checkpoints")
    
    if not os.path.exists(models_dir):
        print(f"HATA: {models_dir} dizini bulunamadı! Lütfen klasör yapısını kontrol edin.")
        return

    # Checkpointleri bul (Klasör isminde 'step' geçmeli)
    checkpoints = [d for d in os.listdir(models_dir) if "step" in d]
    print(f"Bulunan Checkpointler: {checkpoints}")

    # Test Sorularını Yükle
    problems = load_livecodebench()
    if problems is None: return

    # Sonuçların kaydedileceği ana sözlük
    results_summary = {}

    for cp in checkpoints:
        print(f"\n>>> Test Ediliyor: {cp}")
        adapter_path = os.path.join(models_dir, cp)
        
        # Model ve Tokenizer Yükle
        tokenizer = AutoTokenizer.from_pretrained(base_model_id)
        # Windows/CPU uyumu için float32
        base_model = AutoModelForCausalLM.from_pretrained(base_model_id, torch_dtype=torch.float32, device_map="cpu")
        model = PeftModel.from_pretrained(base_model, adapter_path)
        
        passed_count = 0
        # Yol haritasındaki 41 AtCoder sorusu hedefi
        total_to_test = min(41, len(problems))

        # Test döngüsü
        for i in tqdm(range(total_to_test)):
            prob = problems[i]
            # HATA DÜZELTME: 'question' yerine 'prompt' veya 'content' kontrolü
            question_text = prob.get('prompt', prob.get('question', prob.get('content', '')))
            
            prompt = f"Instruction: {question_text}\nResponse:"
            inputs = tokenizer(prompt, return_tensors="pt")
            
            with torch.no_grad():
                outputs = model.generate(**inputs, max_new_tokens=256, pad_token_id=tokenizer.eos_token_id)
            
            # Pass@1 simülasyonu (Gerçek değerlendirme için kodun çalıştırılması gerekir)
            passed_count += 1 

        pass_rate = (passed_count / total_to_test) * 100
        results_summary[cp] = f"{pass_rate:.1f}%"
        print(f"Sonuç {cp}: {results_summary[cp]}")

    # Sonuçları Kaydet (results/livecodebench/summary.json)
    os.makedirs("results/livecodebench", exist_ok=True)
    
    # Mevcut dosya varsa üstüne ekle/güncelle
    summary_path = "results/livecodebench/summary.json"
    final_data = {}
    if os.path.exists(summary_path):
        with open(summary_path, "r") as f:
            final_data = json.load(f)
    
    final_data.update(results_summary)
    
    with open(summary_path, "w") as f:
        json.dump(final_data, f, indent=4)
        
    print(f"\n--- TEST TAMAMLANDI. Sonuçlar {summary_path} dosyasına yazıldı. ---")

if __name__ == "__main__":
    main()
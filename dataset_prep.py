# dataset_prep.py
from datasets import load_dataset
from transformers import AutoTokenizer
import sys
import torch

# --- 1. Dataset Yükleme ve Analiz ---
print("--- 1. Genel Amaçlı Güvenilir Dataset Yükleniyor (tatsu-lab/alpaca) ---")

# En popüler ve erişilebilir dataset'lerden biri (Sadece 1000 örnek)
try:
    dataset = load_dataset("tatsu-lab/alpaca", split="train[:1000]")
    print("Dataset başarıyla yüklendi.")
    print(f"Eğitim verisi sayısı: {len(dataset)}")
    print("Örnek Veri Yapısı (İlk 1 Örnek):")
    print(dataset[0])
except Exception as e:
    print(f"Dataset yüklenirken hata oluştu: {e}")
    sys.exit(1)

# --- 2. Tokenizer Hazırlığı ---
model_id = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_id)

# Tokenizer'ın pad token'ı yoksa son token'ı kullan
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# --- 3. Veri Setini Formatlama ve Tokenizasyon ---
# Alpaca dataset (instruction, input, output) sütunlarına sahiptir.
def format_dataset_for_qwen(example):
    # System Prompt (Artık genel amaçlı)
    system_prompt = "You are a helpful assistant. Please follow the instructions carefully."
    
    # Alpaca'daki 'input' alanı boş olabilir.
    instruction = example['instruction']
    input_data = example['input']
    response = example['output']
    
    if input_data:
        # Input alanı varsa: Talimatı ve Giriş Verisini birleştir
        user_prompt = f"{instruction}\n\nInput:\n{input_data}"
    else:
        user_prompt = instruction # Input yoksa sadece talimat kullanılır
        
    # Qwen Prompt Formatı
    text = (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n{response}<|im_end|>"
    )
    return {"text": text}

# Gerekli sütunları temizlemeden önce tüm veri setini formatla
dataset = dataset.map(format_dataset_for_qwen, remove_columns=['instruction', 'input', 'output'])
dataset = dataset.select_columns(['text']) # Sadece 'text' sütununu tut

# Tokenizasyon fonksiyonu
def tokenize_function(examples):
    # max_length=1024'e kadar kesme işlemi
    return tokenizer(examples["text"], truncation=True, max_length=1024)

# Tüm veri setini token'lara dönüştür
tokenized_dataset = dataset.map(tokenize_function, batched=True, remove_columns=["text"])

print("\n--- Tokenizasyon Tamamlandı ---")
print(f"Tokenize Edilmiş Örnek: {tokenized_dataset[0]['input_ids'][:20]}...")
print(f"Tokenize Edilmiş Dataset Boyutu: {len(tokenized_dataset)} örnek")

# Tokenize edilmiş veri setini kaydet
tokenized_dataset.save_to_disk("tokenized_python_dataset")
print("\nTokenize edilmiş dataset 'tokenized_python_dataset' klasörüne kaydedildi.")
# lora_finetune.py
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer, SFTConfig
from datasets import load_from_disk
import torch
import sys

def train_lora_model():
    model_id = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    
    # 1. Veri setini yükle
    try:
        dataset = load_from_disk("tokenized_python_dataset")
    except Exception as e:
        print(f"Hata: Veri seti bulunamadı: {e}")
        sys.exit(1)

    # 2. Model ve Tokenizer yükle
    print("--- Model ve Tokenizer yükleniyor... ---")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float32,
        device_map="auto"
    )

    # 3. LoRA Ayarları
    lora_config = LoraConfig(
        r=8, 
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)

    # 4. SFTConfig Ayarları
    # 'tokenizer' nesnesini doğrudan buraya ekleyerek uyumsuzluğu çözüyoruz
    sft_config = SFTConfig(
        output_dir="./lora_result",
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        max_steps=50,
        learning_rate=2e-4,
        logging_steps=10,
        save_strategy="no",
        use_cpu=True,
        dataset_text_field="text"
    )

    # 5. Trainer
    # Tokenizer'ı parametre olarak değil, config üzerinden veya otomatik alması için temizledik
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        args=sft_config,
        peft_config=lora_config,
        # max_seq_length sft_config içinde tanımlanmadığı için varsayılanı kullanacak veya otomatik algılayacak
    )

    print("--- Eğitim Başlıyor (İşlemci yükü artacaktır, lütfen bekleyin)... ---")
    trainer.train()

    # 6. Kaydet
    model.save_pretrained("./lora_finetuned_adapter")
    print("--- Başarılı! Adaptör 'lora_finetuned_adapter' klasörüne kaydedildi. ---")

if __name__ == "__main__":
    train_lora_model()
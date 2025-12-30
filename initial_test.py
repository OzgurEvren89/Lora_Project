# initial_test.py
# Bu script, ince ayar yapılmadan önce base modelin yeteneklerini kontrol eder.

from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import torch
import sys

def test_initial_model_capability():
    # --- Model Tanımlama ---
    model_id = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    
    # --- Device ve Quantization Ayarı ---
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Eğer GPU bulunamazsa (sizin durumunuzda False çıktı), 8-bit yükleme denemesi yapılır.
    # CPU'da 8-bit yükleme genellikle çalışmaz, bu yüzden kbit_training'i devre dışı bırakıp CPU'ya yüklüyoruz.
    if device == "cpu":
        # CPU'da bfloat16 veya float16 desteklenmediği için float32 kullanıyoruz
        torch_dtype = torch.float32
        bnb_config = None
        print("\n--- DİKKAT: GPU Bulunamadı (False). Model CPU'ya yüklenecek (Çok Yavaş). ---")
    else:
        # GPU olsaydı 8-bit/bfloat16 kullanırdık.
        torch_dtype = torch.bfloat16
        bnb_config = BitsAndBytesConfig(
             load_in_8bit=True,
             bnb_8bit_compute_dtype=torch.float16,
        )

    try:
        # --- Tokenizer Yükleme ---
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            
        print(f"\n--- {model_id} Yükleniyor... (Bu büyük bir indirmedir) ---")
        
        # --- Model Yükleme ---
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_config, # CPU ise None olur
            torch_dtype=torch_dtype,
            device_map="auto"
        )
        print("Model başarıyla yüklendi.")
    except Exception as e:
        print(f"Model yüklenirken hata oluştu: {e}")
        # Hata durumunda programdan çık
        sys.exit(1)


    # --- Test ve Prompt Hazırlığı (Zorunlu System Prompt) ---
    SYSTEM_PROMPT = "You are an expert Python programmer. Please read the problem carefully before writing any Python code."
    
    test_problem = "Verilen bir tam sayı listesi 'nums' içinde, sadece pozitif sayıların toplamını hesaplayan bir Python fonksiyonu yazın."
    
    # Qwen Prompt Formatı
    prompt = (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{test_problem}<|im_end|>\n"
        f"<|im_start|>assistant"
    )
    
    # Tokenizasyon ve Giriş
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    # --- Inference (Çıkarım) ---
    print("\n--- Model Cevabı Üretiliyor (CPU'da uzun sürebilir)... ---")
    
    # Modeli çalıştırma (Küçük bir deneme için)
    outputs = model.generate(
        **inputs,
        max_new_tokens=256,
        do_sample=True,
        temperature=0.3,
        pad_token_id=tokenizer.eos_token_id
    )

    # Çıktıyı decode etme
    response = tokenizer.decode(outputs[0], skip_special_tokens=False)
    
    # Sadece asistan kısmını ayırma
    start_tag = "<|im_start|>assistant"
    start_index = response.find(start_tag) + len(start_tag)
    final_response = response[start_index:].replace("<|im_end|>", "").strip()

    print("\n=======================================================")
    print("GÖREV 1 SONUCU: Modelin Başlangıç Yeteneği (Inference Testi)")
    print("=======================================================")
    print(f"Problem:\n{test_problem}")
    print("\nModel Cevabı:")
    print(final_response)
    print("=======================================================\n")
    
    # Bu çıktı, Görev 1.3 için belgelenecektir.

if __name__ == "__main__":
    test_initial_model_capability()
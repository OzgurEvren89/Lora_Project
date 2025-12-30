import os
import subprocess
import time
import signal
import threading

# Windows uyumluluğu için resource kütüphanesini korumaya alıyoruz
try:
    import resource
except ImportError:
    resource = None

def execute_code_subprocess(code, inputs=None, timeout=5, memory_limit=512):
    """
    Kodu güvenli bir alt süreçte çalıştırır.
    Windows'ta bellek kısıtlaması (resource) devre dışı bırakılmıştır.
    """
    if inputs is None:
        inputs = ""

    # Geçici dosya oluşturma
    temp_file = "temp_code.py"
    with open(temp_file, "w", encoding="utf-8") as f:
        f.write(code)

    try:
        # Süreci başlat
        start_time = time.time()
        process = subprocess.Popen(
            ["python", temp_file],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            # Windows'ta resource.setrlimit çalışmayacağı için preexec_fn kullanmıyoruz
        )

        try:
            stdout, stderr = process.communicate(input=inputs, timeout=timeout)
            exit_code = process.returncode
        except subprocess.TimeoutExpired:
            process.kill()
            stdout, stderr = "", "Timeout Expired"
            exit_code = -1

        runtime = time.time() - start_time
        return {
            "stdout": stdout,
            "stderr": stderr,
            "exit_code": exit_code,
            "runtime": runtime
        }

    finally:
        if os.path.exists(temp_file):
            os.remove(temp_file)

def evaluate_solution(code, test_cases, timeout=2):
    """
    AtCoder soruları için kodu test caseleriyle karşılaştırır.
    """
    passed_count = 0
    for test_input, expected_output in test_cases:
        result = execute_code_subprocess(code, inputs=test_input, timeout=timeout)
        if result["exit_code"] == 0 and result["stdout"].strip() == expected_output.strip():
            passed_count += 1
    
    return passed_count == len(test_cases) if len(test_cases) > 0 else False
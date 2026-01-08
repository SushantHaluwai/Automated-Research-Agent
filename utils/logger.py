# utils/logger.py
import os

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def safe_print(*args, **kwargs):
    try:
        print(*args, **kwargs)
    except UnicodeEncodeError:
        text = " ".join(str(a) for a in args)
        print(text.encode("utf-8", errors="ignore").decode("utf-8", errors="ignore"))

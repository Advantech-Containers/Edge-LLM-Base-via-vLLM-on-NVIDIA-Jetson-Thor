import os
os.environ["TIKTOKEN_CACHE_DIR"] = "/models/moe-configs/tiktoken"
os.environ["TIKTOKEN_RS_CACHE_DIR"] = "/models/moe-configs/tiktoken"

print("Downloading Harmony GPT-OSS vocab...")
from openai_harmony import load_harmony_encoding, HarmonyEncodingName

load_harmony_encoding(HarmonyEncodingName.HARMONY_GPT_OSS)
print("Done! Vocab is now cached in /models/moe-configs/tiktoken")

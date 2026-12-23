import hashlib
import os
import socket
import sys
import urllib.error
import urllib.request

TIMEOUT_SECONDS = 30

url = "https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken"
script_dir = os.path.dirname(os.path.abspath(__file__))
cache_dir = os.path.join(script_dir, "artifacts", "moe-configs", "tiktoken")
os.makedirs(cache_dir, exist_ok=True)

# tiktoken caches files using the SHA1 hash of the download URL
filename = hashlib.sha1(url.encode()).hexdigest()
filepath = os.path.join(cache_dir, filename)

print(f"Downloading {url}...")
socket.setdefaulttimeout(TIMEOUT_SECONDS)
try:
    urllib.request.urlretrieve(url, filepath)
except (urllib.error.URLError, OSError) as e:
    print(f"[ERROR] Failed to download {url}: {e}", file=sys.stderr)
    sys.exit(1)
print(f"Successfully downloaded to {filepath}!")
print("The Docker container will automatically pick it up from the shared artifacts/moe-configs folder.")

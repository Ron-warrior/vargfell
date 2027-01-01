import subprocess, time, os, json, urllib.request
def sh(c):
    print("$", c, flush=True)
    print(subprocess.run(c, shell=True, capture_output=True, text=True).stdout, flush=True)
sh("nvidia-smi")
sh("free -g")
sh("nproc")
sh("df -h / /kaggle/tmp /kaggle/working 2>&1")
repo = "dsq163/Qwen4-35B-A3B-Uncensored-Abliterated"
res = {}
try:
    files = json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}"))["siblings"]
    names = [f["rfilename"] for f in files if f["rfilename"].endswith(".safetensors")]
    print("safetensors files:", len(names), names[:3])
    name = sorted(names)[0]
    url = f"https://huggingface.co/{repo}/resolve/main/{name}"
    t = time.time(); n = 0
    with urllib.request.urlopen(url) as r, open("/kaggle/tmp/shard.safetensors", "wb") as f:
        while True:
            b = r.read(8 << 20)
            if not b: break
            f.write(b); n += len(b)
    dt = time.time() - t
    res = {"file": name, "MB": n / 1e6, "sec": dt, "MBps": n / 1e6 / dt}
except Exception as e:
    res = {"error": repr(e)}
print("HF_RESULT", json.dumps(res), flush=True)
json.dump(res, open("/kaggle/working/hf_result.json", "w"))
sh("df -h /kaggle/tmp")

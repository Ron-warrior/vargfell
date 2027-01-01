#!/usr/bin/env python3
"""Minimal Kaggle helper that works through the Hark credential proxy.

The sandbox proxy injects the real KGAT_ token as `Authorization: Bearer ...` on
requests to api.kaggle.com / www.kaggle.com. So we send plain POST JSON to
https://api.kaggle.com/v1/<service>/<Method> with NO Authorization header and
NO token in the body. (The official `kaggle` CLI fails here because it
introspects the token by putting it in the request body, which the proxy
does not rewrite.)

Usage:
  python kaggle.py whoami
  python kaggle.py quota
  python kaggle.py push SCRIPT.py --slug my-kernel [--gpu] [--internet] [--shape NvidiaTeslaT4] [--timeout 3600] [--no-run]
  python kaggle.py status my-kernel
  python kaggle.py wait my-kernel [--every 30]
  python kaggle.py output my-kernel [--dir out/]      # prints log, downloads output files
  python kaggle.py run SCRIPT.py --slug my-kernel --gpu --internet --dir out/   # push+wait+output
  python kaggle.py list
"""
import argparse, json, os, sys, time
import requests

API = "https://api.kaggle.com/v1"
USERNAME = os.environ.get("KAGGLE_USERNAME", "rohanprasad1")


def call(service, method, body=None, timeout=120):
    r = requests.post(f"{API}/{service}/{method}", json=body or {}, timeout=timeout)
    ct = r.headers.get("Content-Type", "")
    if "json" not in ct:
        raise RuntimeError(f"{method}: HTTP {r.status_code}, non-JSON response")
    j = r.json()
    if r.status_code >= 400 or (isinstance(j, dict) and "error" in j and j["error"]):
        raise RuntimeError(f"{method}: HTTP {r.status_code} {json.dumps(j)[:500]}")
    return j


def K(method, body=None):
    return call("kernels.KernelsApiService", method, body)


def whoami():
    # Mints a 60 s access token just to learn the username; the token is discarded.
    j = call("users.AccountService", "GenerateAccessToken", {"expirationDuration": "60s"})
    return {"userName": j.get("userName"), "userId": j.get("userId")}


def quota():
    return K("GetAcceleratorQuotaStatistics")


def ref(slug):
    return slug if "/" in slug else f"{USERNAME}/{slug}"


def push(path, slug, gpu=False, internet=False, shape=None, private=True, timeout=None, title=None, no_run=False):
    src = open(path).read()
    kind = "notebook" if path.endswith(".ipynb") else "script"
    body = {
        "slug": ref(slug), "newTitle": title or slug.split("/")[-1], "text": src,
        "language": "python", "kernelType": kind, "isPrivate": private,
        "enableGpu": gpu, "enableInternet": internet,
    }
    if gpu:
        body["machineShape"] = shape or "NvidiaTeslaT4"  # NvidiaTeslaT4 == "GPU T4 x2"
    if no_run:
        body["kernelExecutionType"] = "QUICK_SAVE"  # save version without executing
    if timeout:
        body["sessionTimeoutSeconds"] = int(timeout)
    return K("SaveKernel", body)


def status(slug):
    owner, s = ref(slug).split("/")
    return K("GetKernelSessionStatus", {"userName": owner, "kernelSlug": s})


def wait(slug, every=30, limit=4 * 3600):
    t0 = time.time()
    last = None
    while time.time() - t0 < limit:
        st = status(slug)
        s = st.get("status")
        if s != last:
            print(f"[{int(time.time()-t0)}s] {s} {st.get('failureMessage','')}", file=sys.stderr, flush=True)
            last = s
        if s in ("COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "CANCELLED"):
            return st
        time.sleep(every)
    raise TimeoutError(slug)


def output(slug, outdir=None):
    owner, s = ref(slug).split("/")
    j = K("ListKernelSessionOutput", {"userName": owner, "kernelSlug": s})
    log = j.get("log") or ""
    text = log
    try:  # log is a JSON list of {stream_name, time, data}
        text = "".join(e.get("data", "") for e in json.loads(log))
    except Exception:
        pass
    if outdir:
        os.makedirs(outdir, exist_ok=True)
        open(os.path.join(outdir, "log.txt"), "w").write(text)
        for f in j.get("files", []):
            name, url = f.get("fileName"), f.get("url")
            if name and url:
                r = requests.get(url, timeout=300)
                p = os.path.join(outdir, name)
                os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
                open(p, "wb").write(r.content)
    return text, [f.get("fileName") for f in j.get("files", [])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("arg", nargs="?")
    ap.add_argument("--slug")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--internet", action="store_true")
    ap.add_argument("--shape")
    ap.add_argument("--timeout", type=int)
    ap.add_argument("--every", type=int, default=30)
    ap.add_argument("--dir")
    ap.add_argument("--no-run", action="store_true")
    a = ap.parse_args()
    if a.cmd == "whoami":
        print(json.dumps(whoami()))
    elif a.cmd == "quota":
        print(json.dumps(quota(), indent=1))
    elif a.cmd == "list":
        print(json.dumps(K("ListKernels", {"user": USERNAME, "pageSize": 50}), indent=1))
    elif a.cmd == "push":
        print(json.dumps(push(a.arg, a.slug, a.gpu, a.internet, a.shape, timeout=a.timeout, no_run=a.no_run)))
    elif a.cmd == "status":
        print(json.dumps(status(a.arg)))
    elif a.cmd == "wait":
        print(json.dumps(wait(a.arg, a.every)))
    elif a.cmd == "output":
        text, files = output(a.arg, a.dir)
        print(text); print("FILES:", files)
    elif a.cmd == "run":
        print(json.dumps(push(a.arg, a.slug, a.gpu, a.internet, a.shape, timeout=a.timeout)))
        time.sleep(10)
        print(json.dumps(wait(a.slug, a.every)))
        text, files = output(a.slug, a.dir)
        print(text); print("FILES:", files)
    else:
        ap.error("unknown cmd")


if __name__ == "__main__":
    main()

# Kaggle from the sandbox (checked 2027-01-01 05:50 GMT)

## Status
- **Auth works.** Account `rohanprasad1` (userId 39125631). Vault service `kaggle` (bearer, hosts www.kaggle.com + api.kaggle.com): the proxy adds `Authorization: Bearer <real KGAT token>` to each request.
- **Quota readable:** GPU 30 h/week (108000 s), 0 used. TPU 20 h/week, 0 used. The weekly reset is Sat 2027-01-02 00:00 GMT.
- **Running kernels is BLOCKED by Kaggle:** `SaveKernel` returns `"Your account is too new to run notebooks. Please try again later."` This happens for both the GPU T4x2 + internet probe and a CPU-only hello script. The block is about account age, not phone verification: the GPU quota is already granted. Forum reports from Dec 2026 show the same message on phone- and ID-verified accounts. Kaggle gives no documented wait time, and users say it cleared on its own after some hours or days (kaggle.com/discussions/product-feedback/772075, reddit r/kaggle 1yvttkm). Nothing on our side can lift it.
- **Still works during the block:** quota, listing, and quick-save (`--no-run`). The probe is saved as a private kernel `rohanprasad1/glint-probe` (v1, not run, GPU T4x2 + internet set). Per the forum, private dataset creation also works, but I haven't tested it here.

## How to call the API
- **Don't use the official `kaggle` CLI (2.2.6).** It checks the token by sending it in the request body (`security.OAuthService/IntrospectToken`), and the proxy only rewrites headers. The server answers "Token too small: proxy-managed".
- **Call the API directly instead:** `POST https://api.kaggle.com/v1/<service>/<Method>` with a JSON body. Send no Authorization header, or any header at all, because the proxy injects it either way.
  - Quota: `kernels.KernelsApiService/GetAcceleratorQuotaStatistics` `{}`
  - Username: `users.AccountService/GenerateAccessToken` `{"expirationDuration":"60s"}` returns `userName`. It mints a 60 s token, which we throw away.
  - Push: `kernels.KernelsApiService/SaveKernel` `{slug:"user/slug", newTitle, text, language:"python", kernelType:"script", isPrivate, enableGpu, enableInternet, machineShape:"NvidiaTeslaT4" (= T4 x2), sessionTimeoutSeconds, kernelExecutionType:"QUICK_SAVE" for no-run}`. Errors come back as HTTP 200 with an `error` field.
  - Status: `GetKernelSessionStatus` `{userName, kernelSlug}`. Output + log: `ListKernelSessionOutput` `{userName, kernelSlug}`.
- Placeholder files `~/.kaggle/access_token` and `access_token_cache.json` are still there from the earlier CLI attempt. The helper ignores them.

## Helper: `notes/kaggle/kaggle.py`
```
python kaggle.py whoami | quota | list
python kaggle.py push probe/probe.py --slug glint-probe --gpu --internet --timeout 1800 [--no-run]
python kaggle.py status glint-probe
python kaggle.py wait glint-probe
python kaggle.py output glint-probe --dir out/
python kaggle.py run probe/probe.py --slug glint-probe --gpu --internet --dir out/   # push+wait+fetch
```
The probe script is `probe/probe.py`. It prints nvidia-smi, free, nproc, and df for / /kaggle/tmp /kaggle/working. Then it times a download of the first safetensors shard of `dsq163/Qwen4-35B-A3B-Uncensored-Abliterated` to /kaggle/tmp and writes `HF_RESULT` to `hf_result.json`.

**To run once the account-age block lifts**, use the `run` line above. The GPU, RAM, disk and HF MB/s results aren't measured yet.

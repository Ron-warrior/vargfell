"""Ckpt reader copied from work/trackb/gptq_layers.py."""
import os, json, torch
import numpy as np, struct
LM = 'model.language_model'


class Ckpt:  # minimal BF16 safetensors reader (avoids importing qwen4_ref / transformers)
    def __init__(self, d):
        self.d = d
        self.wm = json.load(open(os.path.join(d, 'model.safetensors.index.json')))['weight_map']

    def get(self, name, dtype=None):
        p = os.path.join(self.d, self.wm[name])
        with open(p, 'rb') as fh:
            n = struct.unpack('<Q', fh.read(8))[0]
            h = json.loads(fh.read(n))[name]
            a, b = h['data_offsets']
            fh.seek(8 + n + a)
            buf = np.frombuffer(fh.read(b - a), np.int16)
        assert h['dtype'] == 'BF16'
        return torch.from_numpy(buf.copy()).view(torch.bfloat16).reshape(h['shape'])

    def experts(self, name, es):
        """Only the listed experts of an [E, n, k] BF16 tensor (keeps RAM small)."""
        p = os.path.join(self.d, self.wm[name])
        out = {}
        with open(p, 'rb') as fh:
            n = struct.unpack('<Q', fh.read(8))[0]
            h = json.loads(fh.read(n))[name]
            a, _ = h['data_offsets']
            shp = h['shape']
            per = shp[1] * shp[2] * 2
            for e in es:
                fh.seek(8 + n + a + e * per)
                buf = np.frombuffer(fh.read(per), np.int16)
                out[e] = torch.from_numpy(buf.copy()).view(torch.bfloat16).reshape(shp[1], shp[2])
        return out



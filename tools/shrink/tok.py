"""Light Qwen4 tokenizer (no transformers import): tiktoken BPE + specials from tokenizer_config.json,
plus the official chat encoder weights/qwen4/encoding_qwen4.py. Same ids as Qwen4Tokenizer."""
import json, os, sys, importlib.util
import tiktoken
from tiktoken.load import load_tiktoken_bpe
ROOT = "/workspace/projects/2554668e-f762-41d0-b4cc-d100d6bf4281"
W = f"{ROOT}/weights/qwen4"
PAT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)" r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+" r"|\p{N}"
       r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*" r"|\s*[\r\n]+" r"|\s+(?!\S)" r"|\s+")

class Tok:
    def __init__(self):
        cfg = json.load(open(f"{W}/tokenizer_config.json"))
        known = {int(k): (v["content"] if isinstance(v, dict) else str(v)) for k, v in cfg.get("added_tokens_decoder", {}).items()}
        ranks = load_tiktoken_bpe(f"{W}/tiktoken.model")
        self.nbase = len(ranks)
        self.special = {known.get(i, f"<|reserved_token_{i}|>"): i for i in range(self.nbase, self.nbase + 276)}
        self.enc = tiktoken.Encoding(name="qwen4", pat_str=PAT, mergeable_ranks=ranks, special_tokens=self.special)
        self.ranks = ranks
    def tokenize_segment(self, text, *, allow_special=False):
        if allow_special:
            return self.enc.encode(text, allowed_special="all")
        return self.enc.encode(text, disallowed_special=())
    def encode_ordinary_batch(self, texts):
        return self.enc.encode_ordinary_batch(texts, num_threads=2)
    def decode(self, ids, **kw):
        return self.enc.decode([ids] if isinstance(ids, int) else ids)

_spec = importlib.util.spec_from_file_location("encoding_qwen4", f"{W}/encoding_qwen4.py")
E = importlib.util.module_from_spec(_spec); sys.modules["encoding_qwen4"] = E; _spec.loader.exec_module(E)
TOK = Tok()
ENC = E.Qwen4ChatEncoder(TOK)

def chat_ids(messages, gen=True, thinking="off"):
    segs = ENC.encode(messages, add_generation_prompt=gen, reasoning_effort=thinking)
    return ENC.to_tokens(segs)

if __name__ == "__main__":
    ids = chat_ids([{"role": "user", "content": "What is 2+2?"}])
    print(len(ids), ids); print(repr(TOK.decode(ids)))

class PrunedTok(Tok):
    """Tokenizer restricted to kept base-token ids (original id values are kept; specials all kept).
    The keep set is closed under BPE intermediates (english/analyze.py), so text whose original tokens are all
    kept tokenizes identically; other text falls back to kept sub-pieces (always lossless: all 256 bytes kept)."""
    def __init__(self, keep_ids):
        super().__init__()
        keep = set(int(i) for i in keep_ids)
        ranks = {b: r for b, r in self.ranks.items() if r in keep}
        self.ranks = ranks
        self.enc = tiktoken.Encoding(name="qwen4-en", pat_str=PAT, mergeable_ranks=ranks, special_tokens=self.special,
                                     explicit_n_vocab=None)

def pruned_chat_ids(ptok, messages, gen=True, thinking="off"):
    enc = E.Qwen4ChatEncoder(ptok)
    return enc.to_tokens(enc.encode(messages, add_generation_prompt=gen, reasoning_effort=thinking))

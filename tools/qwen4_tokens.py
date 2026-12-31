#!/usr/bin/env python3
"""Build the calibration and evaluation token sequences for the Qwen4 converter /
validation with the official Qwen4 tokenizer + chat encoder (tiktoken based).

  python3 qwen4_tokens.py <qwen4 weights dir> <vargfell repo dir> <outdir>

Writes calib_tokens.json (~3k tokens) and eval_tokens.json (~2.2k tokens), each a
single sequence mixing code, maths and a chat conversation in the Qwen4 template,
plus tokenizer_cases.json (strings + reference ids) to check the Rust tokenizer.
"""
import json, os, sys

wdir, repo, out = sys.argv[1:4]
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(wdir, trust_remote_code=True)


def chat(messages, **kw):
    return tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=False, **kw)


def text(s):
    return tok.encode(s, allow_special_tokens=False)


def read(p, a, b):
    lines = open(os.path.join(repo, p), encoding="utf-8").read().splitlines()
    return "\n".join(lines[a:b]) + "\n"


MATH_CALIB = r"""Theorem. For every integer n >= 1, the sum 1 + 3 + 5 + ... + (2n - 1) equals n^2.

Proof. We argue by induction on n. For n = 1 the sum is 1 = 1^2. Suppose the claim holds for some n >= 1, i.e. sum_{k=1}^{n} (2k - 1) = n^2. Then
  sum_{k=1}^{n+1} (2k - 1) = n^2 + (2(n + 1) - 1) = n^2 + 2n + 1 = (n + 1)^2,
which is the claim for n + 1. By induction it holds for all n. QED

Example 2. Solve the system x + 2y = 7, 3x - y = 7. From the first equation x = 7 - 2y; substituting, 3(7 - 2y) - y = 7, so 21 - 7y = 7 and y = 2, hence x = 3. Check: 3 + 4 = 7 and 9 - 2 = 7.

Example 3. Compute the integral of x e^{x} dx. Integrate by parts with u = x, dv = e^x dx: the result is x e^x - e^x + C. Differentiating, e^x + x e^x - e^x = x e^x, as required.

Lemma (AM-GM for two numbers). For a, b >= 0 we have (a + b)/2 >= sqrt(ab), with equality iff a = b. Indeed (sqrt(a) - sqrt(b))^2 >= 0 expands to a + b - 2 sqrt(ab) >= 0.

Exercise. Let f(x) = x^3 - 6x^2 + 9x + 1. Then f'(x) = 3x^2 - 12x + 9 = 3(x - 1)(x - 3), so f has a local maximum at x = 1 with f(1) = 5 and a local minimum at x = 3 with f(3) = 1. The second derivative f''(x) = 6x - 12 vanishes at x = 2, the inflection point.
"""

MATH_EVAL = r"""Problem. Show that sqrt(2) is irrational, then find all real solutions of x^4 - 5x^2 + 4 = 0, and finally evaluate the limit of (1 + 1/n)^n as n -> infinity.

Part 1. Assume sqrt(2) = p/q with p, q positive integers and gcd(p, q) = 1. Squaring gives p^2 = 2 q^2, so p^2 is even, hence p is even; write p = 2r. Then 4 r^2 = 2 q^2, i.e. q^2 = 2 r^2, so q is even as well. This contradicts gcd(p, q) = 1, therefore sqrt(2) is irrational.

Part 2. Put y = x^2 >= 0. The equation becomes y^2 - 5y + 4 = 0 = (y - 1)(y - 4), so y = 1 or y = 4. Consequently x in {-2, -1, 1, 2}. Each root can be checked directly: for x = 2, 16 - 20 + 4 = 0.

Part 3. Let a_n = (1 + 1/n)^n. By the binomial theorem
  a_n = sum_{k=0}^{n} C(n, k) n^{-k} = sum_{k=0}^{n} (1/k!) prod_{j=0}^{k-1} (1 - j/n).
Every product is at most 1 and increases with n, so a_n is increasing and bounded above by sum 1/k! < 3. Hence a_n converges; its limit is the number e = 2.71828..., and ln(a_n) = n ln(1 + 1/n) = 1 - 1/(2n) + O(1/n^2) -> 1 confirms it.

Remark. The same method shows that for any real x, (1 + x/n)^n -> e^x, and the convergence is uniform on bounded sets. A quick numerical table: n = 10 gives 2.5937, n = 100 gives 2.7048, n = 1000 gives 2.7169.

Bonus. The matrix A = [[2, 1], [1, 2]] has characteristic polynomial (2 - t)^2 - 1 = (t - 1)(t - 3), eigenvalues 1 and 3 with eigenvectors (1, -1) and (1, 1). Therefore A^k = (1/2) [[3^k + 1, 3^k - 1], [3^k - 1, 3^k + 1]] for every k >= 0.
"""

CHAT_CALIB = [
    {"role": "user", "content": "What's a good way to keep sourdough starter alive while I'm travelling for two weeks?"},
    {"role": "assistant", "reasoning_content": "The user wants practical advice for storing a sourdough starter for two weeks. Options: refrigerate after feeding with a stiffer starter, or dry it. Two weeks in the fridge is fine for a healthy starter.",
     "content": "Feed it, let it get bubbly for an hour or two, then put it in the fridge in a jar with a loose lid. A mature starter easily survives two weeks cold. When you're back, discard most of it and give it two or three feeds at room temperature before baking. If you want insurance, smear a spoonful thinly on baking paper, let it dry completely, and keep the flakes in a sealed bag."},
    {"role": "user", "content": "And if it smells like nail polish remover when I get back?"},
    {"role": "assistant", "reasoning_content": "Acetone smell means it's hungry; it is not spoiled.",
     "content": "That's just a hungry starter producing acetic notes. Pour off the grey liquid, keep a tablespoon, and feed it 1:5:5 starter:flour:water twice a day. It'll smell yeasty again within a day or two."},
]

CHAT_EVAL = [
    {"role": "user", "content": "I'm planning a 3-day hike in the Wicklow Mountains in late March. What should I pack, and how do I deal with wet weather?"},
    {"role": "assistant", "reasoning_content": "Late March in Wicklow: cold (2-10 C), frequent rain, wind on exposed ridges, boggy ground. Key items: waterproof shell jacket and trousers, layering, waterproof boots with gaiters, map and compass because fog is common, spare dry clothes in dry bags. Also water purification, food, headtorch since days are about 12 hours. Mention Wicklow Way, hostels or wild camping rules.",
     "content": "Late March in Wicklow usually means 2 to 10 degrees, frequent showers and strong wind on the ridges, so plan for wet and cold rather than hoping for sun.\n\n**Clothing (layers):**\n- Merino or synthetic base layer, a fleece mid layer, and a light insulated jacket for breaks\n- A proper waterproof shell jacket *and* overtrousers\n- Hat, gloves (plus a spare pair), buff\n\n**Feet:** waterproof boots that are already broken in, gaiters for the bogs, and a fresh pair of socks for every day kept in a dry bag.\n\n**Navigation:** fog rolls in fast on Lugnaquilla and the Wicklow Way can be poorly marked on open bog, so carry the OSi map, a compass, and a downloaded offline map with a power bank.\n\n**Wet-weather tactics:** pack everything inside a liner bag, keep one set of dry clothes that you only wear in camp or the hostel, start early so you are off exposed ground before afternoon squalls, and check Met Eireann's mountain forecast each morning."},
    {"role": "user", "content": "Can you write me a quick Python function that converts a GPX track's total ascent into an estimated hiking time using Naismith's rule?"},
    {"role": "assistant", "reasoning_content": "Naismith: 1 hour per 5 km horizontal plus 1 hour per 600 m ascent. Write a function taking distance_km and ascent_m, maybe parse GPX with xml.etree. Keep it simple: compute distance via haversine between track points and ascent as sum of positive elevation differences.",
     "content": "```python\nimport math\nimport xml.etree.ElementTree as ET\n\nNS = {\"g\": \"http://www.topografix.com/GPX/1/1\"}\n\ndef haversine(lat1, lon1, lat2, lon2):\n    r = 6371.0\n    p1, p2 = math.radians(lat1), math.radians(lat2)\n    dp, dl = p2 - p1, math.radians(lon2 - lon1)\n    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2\n    return 2 * r * math.asin(math.sqrt(a))\n\ndef naismith_hours(gpx_path: str) -> float:\n    pts = ET.parse(gpx_path).getroot().findall(\".//g:trkpt\", NS)\n    dist = ascent = 0.0\n    for a, b in zip(pts, pts[1:]):\n        dist += haversine(float(a.get(\"lat\")), float(a.get(\"lon\")), float(b.get(\"lat\")), float(b.get(\"lon\")))\n        ea, eb = float(a.findtext(\"g:ele\", \"0\", NS)), float(b.findtext(\"g:ele\", \"0\", NS))\n        ascent += max(0.0, eb - ea)\n    return dist / 5.0 + ascent / 600.0\n```\n\nFor a 20 km day with 900 m of climbing this gives 4 + 1.5 = 5.5 hours of moving time; add about 10 minutes per hour for breaks."},
]


def build(parts):
    ids = []
    for p in parts:
        ids.extend(p)
    return ids


calib = build([
    text(read("crates/vargfell-core/src/engine.rs", 0, 110)),
    text(MATH_CALIB),
    chat(CHAT_CALIB, reasoning_effort="high"),
    text(read("crates/vargfell-core/src/q4.rs", 0, 80)),
    text("La lumière du matin traversait les volets ; « Encore cinq minutes », murmura-t-elle. 東京の朝はいつも早い。Der Zug nach Berlin hat zehn Minuten Verspätung.\n"),
])
evals = build([
    text(read("crates/vargfell/src/server.rs", 0, 70)),
    text(MATH_EVAL),
    chat(CHAT_EVAL, reasoning_effort="high"),
])
os.makedirs(out, exist_ok=True)
json.dump({"ids": calib}, open(os.path.join(out, "calib_tokens.json"), "w"))
json.dump({"ids": evals}, open(os.path.join(out, "eval_tokens.json"), "w"))

# tokenizer / template cases for the Rust implementation
cases = []
for s in [
    "Hello world", " leading space", "The capital of France is", "naïve café — déjà vu", "1234567 + 89 = 1234656",
    "def f(x):\n    return x**2  # square\n\n\n", "東京の朝はいつも早い。", "emoji 🙂👍🏽 and tabs\tand\r\nCRLF",
    "I'm here, you're there, it's 'quoted' and THEY'LL", "<|im_start|> is literal text here <think>", "   \n\n  multiple   spaces  ",
    MATH_EVAL[:400], read("crates/vargfell/src/server.rs", 0, 30),
]:
    cases.append({"text": s, "ids": text(s)})
templ = []
for effort in ["high", "off", "low"]:
    msgs = CHAT_EVAL[:1]
    templ.append({"effort": effort, "messages": msgs, "ids": tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, reasoning_effort=effort)})
templ.append({"effort": "high", "messages": CHAT_EVAL[:3], "ids": tok.apply_chat_template(CHAT_EVAL[:3], tokenize=True, add_generation_prompt=True, reasoning_effort="high")})
templ.append({"effort": "high", "messages": [{"role": "system", "content": "You are terse."}] + CHAT_CALIB[:3], "ids": tok.apply_chat_template([{"role": "system", "content": "You are terse."}] + CHAT_CALIB[:3], tokenize=True, add_generation_prompt=True, reasoning_effort="high")})
json.dump({"text": cases, "chat": templ}, open(os.path.join(out, "tokenizer_cases.json"), "w"), ensure_ascii=False, indent=0)
print("calib", len(calib), "eval", len(evals))

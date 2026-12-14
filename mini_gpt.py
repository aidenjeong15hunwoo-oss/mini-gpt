"""
mini_gpt.py - 글 쓰는 작은 언어모델(GPT) 학습 프로그램 (글자 단위, 한국어 OK)

준비:   pip install torch
데이터: python make_qa.py                       (질문/답 데이터 qa.txt 만들기)
학습:   python mini_gpt.py train --data qa.txt --size small
         → 학습하는 동안 http://localhost:1000 에서 남은 시간 확인
         → http://localhost:1000/playground 에서 바로 질문해 보기
질문만: python mini_gpt.py serve                 (학습된 모델로 localhost:1000/playground 열기)
터미널: python mini_gpt.py chat
글쓰기: python mini_gpt.py generate --prompt "옛날 옛적에" --tokens 400

크기(--size)
  tiny   약 0.5M 파라미터  - CPU로도 가능, 동작 확인용
  small  약 3M            - CPU 10~20분 / GPU 1~2분
  medium 약 10M           - 중규모 (GPU 권장)

데이터(--data): UTF-8 .txt 파일. 질문에 답하게 하려면 아래 형식(빈 줄로 구분):
      질문: 대한민국의 수도는?
      답: 서울이에요.

      질문: 물은 몇 도에서 끓어?
      답: 보통 100도에서 끓어요.
웹 페이지를 끄려면 --port 0, 다른 번호는 --port 8000 처럼.
(맥/리눅스에서는 1024보다 작은 포트가 막혀 있을 수 있어요. 그럴 땐 --port 8000)
이어서 학습: --resume
"""
import argparse
import json
import math
import os
import threading
import time
import webbrowser
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PRESETS = {
    "tiny":   dict(n_layer=2, n_head=4, n_embd=128, block_size=128),
    "small":  dict(n_layer=4, n_head=4, n_embd=256, block_size=128),
    "medium": dict(n_layer=6, n_head=6, n_embd=384, block_size=256),
    "large":  dict(n_layer=8, n_head=8, n_embd=512, block_size=256),   # 약 26M, GPU 전용
}


# ------------------------------------------------------------------ 모델
class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd, n_head, dropout):
        super().__init__()
        assert n_embd % n_head == 0
        self.n_head, self.dropout = n_head, dropout
        self.qkv = nn.Linear(n_embd, 3 * n_embd)
        self.proj = nn.Linear(n_embd, n_embd)
        self.resid_drop = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.size()
        q, k, v = self.qkv(x).split(C, dim=2)
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(y))


class MLP(nn.Module):
    def __init__(self, n_embd, dropout):
        super().__init__()
        self.fc = nn.Linear(n_embd, 4 * n_embd)
        self.proj = nn.Linear(4 * n_embd, n_embd)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.drop(self.proj(F.gelu(self.fc(x))))


class Block(nn.Module):
    def __init__(self, n_embd, n_head, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, dropout)
        self.ln2 = nn.LayerNorm(n_embd)
        self.mlp = MLP(n_embd, dropout)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, vocab_size, n_layer, n_head, n_embd, block_size, dropout=0.1):
        super().__init__()
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(block_size, n_embd)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(Block(n_embd, n_head, dropout) for _ in range(n_layer))
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size, bias=False)
        self.tok_emb.weight = self.head.weight  # 가중치 공유
        self.apply(self._init)
        for name, p in self.named_parameters():
            if name.endswith("proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * n_layer))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.block_size, "입력이 block_size보다 길어요"
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        for b in self.blocks:
            x = b(x)
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.8, top_k=40):
        self.eval()
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.block_size:])
            logits = logits[:, -1, :] / max(temperature, 1e-5)
            if top_k:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            nxt = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
            idx = torch.cat([idx, nxt], dim=1)
        return idx


# ------------------------------------------------------------------ 유틸
def pick_device(name):
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_batch(data, batch_size, block_size, device):
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + 1 + block_size] for i in ix])
    return x.to(device), y.to(device)


def decode(ids, itos):
    return "".join(itos[i] for i in ids)


UNK = "□"  # 드문 글자 대신 쓰는 기호


def count_params(model):
    return sum(p.numel() for p in model.parameters())


import ast as _ast, operator as _op, re as _re
from fractions import Fraction as _Fr
import sys as _sys
if hasattr(_sys, 'set_int_max_str_digits'): _sys.set_int_max_str_digits(0)

def _fmt_frac(f):
    neg = f < 0; f = abs(f)
    ip = f.numerator // f.denominator; rem = f.numerator % f.denominator
    d = ""
    for _ in range(10):
        rem *= 10; d += str(rem // f.denominator); rem %= f.denominator
        if rem == 0: break
    d = d.rstrip("0") if rem == 0 else d.rstrip("0")
    return ("-" if neg else "") + str(ip) + ("." + d if d else "")


# ------------------------------------------------------------------ 미적분 질문 (미분/도함수/적분)
# 질문 표현이 달라도(띄어쓰기, 말끝, x³ / x**3 ...) 식을 뽑아서 계산해요.
# 계산 순서: 1) 환경변수 CALC_API_URL (미적분 사이트 API) 2) sympy가 있으면 sympy 3) 내장 다항식 계산기
_SUP = {"⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4", "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9"}


def _latex_to_plain(s):
    """LaTeX 식($\\frac{d}{dx}...$)을 일반 식으로 바꿔요."""
    if "\\" not in s and "$" not in s: return s
    s = s.replace("$", " ")
    s = _re.sub(r"\\int\b|\\,?\s*dx\b", " ", s)
    s = _re.sub(r"\\frac\s*\{\s*d\s*\}\s*\{\s*dx\s*\}", " ", s)
    for _ in range(4):
        s = _re.sub(r"\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"((\1)/(\2))", s)
        s = _re.sub(r"\\sqrt\s*\{([^{}]*)\}", r"sqrt(\1)", s)
    s = _re.sub(r"\\(left|right|big|Big)\b", "", s)
    s = _re.sub(r"\\[,;:! ]", " ", s)
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("\\pi", "pi")
    s = s.replace("\\arctan", "atan").replace("\\arcsin", "asin").replace("\\arccos", "acos").replace("\\ln", "log")
    s = _re.sub(r"\\(sin|cos|tan|sec|csc|cot|sinh|cosh|tanh|exp|log)\b", r"\1", s)
    s = s.replace("{", "(").replace("}", ")").replace("[", "(").replace("]", ")")
    return s


def _norm_expr(s):
    s = _latex_to_plain(s)
    s = _re.sub("[⁰¹²³⁴⁵⁶⁷⁸⁹]+", lambda m: "^" + "".join(_SUP[c] for c in m.group(0)), s)
    import unicodedata as _ud
    s = _ud.normalize("NFKC", s)
    s = _re.sub(r"\barc(sin|cos|tan)\b", r"a\1", s)
    s = _re.sub(r"\bln\b", "log", s)
    s = s.replace("**", "^").replace("×", "*").replace("·", "*").replace("−", "-").replace("X", "x")
    return s


def _calculus_parse(q):
    """질문에서 (연산, 식)을 뽑아요. 못 뽑으면 None."""
    t = _norm_expr(q)
    kws = _re.findall(r"미분|도함수|적분", t)
    if not kws or len(set(kws)) > 1 or "미적분" in t:
        return None
    op = "integral" if kws[0] == "적분" else "diff"
    m = _re.search(r"미분|도함수|적분", t)
    before, after = t[:m.start()], t[m.end():]
    pat = r"[0-9a-z+\-*/^().\s]+"
    def pick(text):
        text = _re.sub(r"(f|y)\s*\(?\s*x?\s*\)?\s*=", " ", text)
        text = _re.sub(r"d\s*/\s*dx", " ", text)
        text = _re.sub(r"x\s*(로|에\s*대해서?|에\s*대한|에\s*관해서?)", " ", text)
        runs = [r.strip() for r in _re.findall(pat, text) if _re.search(r"[0-9x]", r)]
        runs = [r for r in runs if _re.search(r"[0-9x]", r)]
        return runs[-1] if runs else None
    e = pick(before)
    if e is None:
        a = _re.sub(r"^[가-힣\s:,]+", "", after)
        mm = _re.match(pat, a)
        e = mm.group(0).strip() if mm else None
    if not e or "x" not in e:
        return None
    e = _re.sub(r"\s+", "", e)
    if _re.search(r"[a-wyz]", e):  # 함수 이름(sin 등) 또는 다른 문자는 sympy/API만 처리
        e_ok = False
    else:
        e_ok = True
    return op, e, e_ok


def _poly_calc(op, e):
    toks = _re.findall(r"\d+\.\d+|\d+|x|[+\-*/^()]", e)
    if "".join(toks) != e: return None
    out = []
    for i, tk in enumerate(toks):
        if out and (out[-1][-1:].isdigit() or out[-1] in ("x", ")")) and (tk[:1].isdigit() or tk in ("x", "(")):
            out.append("*")
        out.append(tk)
    py = "".join(out).replace("^", "**")
    P = dict  # {지수: Fraction}
    def padd(a, b, sg=1):
        r = dict(a)
        for k, v in b.items():
            r[k] = r.get(k, 0) + sg * v
            if r[k] == 0: del r[k]
        return r
    def pmul(a, b):
        r = {}
        for k1, v1 in a.items():
            for k2, v2 in b.items():
                r[k1 + k2] = r.get(k1 + k2, 0) + v1 * v2
        return {k: v for k, v in r.items() if v != 0}
    def ev(n):
        if isinstance(n, _ast.Expression): return ev(n.body)
        if isinstance(n, _ast.Constant) and isinstance(n.value, (int, float)):
            v = _Fr(repr(n.value)); return {0: v} if v != 0 else {}
        if isinstance(n, _ast.Name) and n.id == "x": return {1: _Fr(1)}
        if isinstance(n, _ast.UnaryOp) and isinstance(n.op, _ast.USub): return padd({}, ev(n.operand), -1)
        if isinstance(n, _ast.UnaryOp) and isinstance(n.op, _ast.UAdd): return ev(n.operand)
        if isinstance(n, _ast.BinOp):
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, _ast.Add): return padd(a, b)
            if isinstance(n.op, _ast.Sub): return padd(a, b, -1)
            if isinstance(n.op, _ast.Mult): return pmul(a, b)
            if isinstance(n.op, _ast.Div):
                if set(b) != {0}: raise ValueError
                return {k: v / b[0] for k, v in a.items()}
            if isinstance(n.op, _ast.Pow):
                if set(b) != {0} or b[0].denominator != 1 or not (0 <= b[0] <= 20): raise ValueError
                r = {0: _Fr(1)}
                for _ in range(int(b[0])): r = pmul(r, a)
                return r
        raise ValueError
    try:
        p = ev(_ast.parse(py, mode="eval"))
    except Exception:
        return None
    r = {}
    for k, v in p.items():
        if op == "diff":
            if k > 0: r[k - 1] = r.get(k - 1, 0) + v * k
        else:
            r[k + 1] = r.get(k + 1, 0) + v / (k + 1)
    r = {k: v for k, v in r.items() if v != 0}
    if not r: return "0" if op == "diff" else "C"
    parts = []
    for k in sorted(r, reverse=True):
        c = r[k]; sg = "-" if c < 0 else "+"; c = abs(c)
        xs = "" if k == 0 else ("x" if k == 1 else f"x^{k}")
        if k == 0: body = str(c.numerator) + (f"/{c.denominator}" if c.denominator != 1 else "")
        else:
            num = "" if c.numerator == 1 else str(c.numerator)
            body = num + xs + (f"/{c.denominator}" if c.denominator != 1 else "")
        parts.append((sg, body))
    s = ("-" if parts[0][0] == "-" else "") + parts[0][1]
    for sg, body in parts[1:]: s += f" {sg} {body}"
    return s + (" + C" if op == "integral" else "")


_SUPMAP = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")
def _to_sup(t):
    import re as _r
    return _r.sub(r"\^(-?\d+)", lambda m: m.group(1).translate(_SUPMAP), t)

def calculus_answer(q):
    """미분/적분 질문이면 계산해서 '...이에요.' 로 답해요. 아니면 None."""
    try:
        pr = _calculus_parse(q)
    except Exception:
        return None
    if pr is None: return None
    op, e, simple = pr
    ans = None
    url = os.environ.get("CALC_API_URL", "").strip()
    key = os.environ.get("CALC_API_KEY", "").strip()
    if url:  # 미적분 사이트 API: POST {"op":"diff"|"integrate","expr":"x^3"} + Authorization: Bearer 키 -> {"ok","understood","result",...}
        try:
            import json as _j, urllib.request as _u
            hd = {"Content-Type": "application/json"}
            if key: hd["Authorization"] = "Bearer " + key
            req = _u.Request(url, data=_j.dumps({"op": "diff" if op == "diff" else "integrate", "expr": e}).encode("utf-8"), headers=hd)
            with _u.urlopen(req, timeout=8) as r:
                js = _j.loads(r.read().decode("utf-8"))
            a = js.get("result") if js.get("ok", True) else None
            if a: ans = _clean_math(str(a), op)
        except Exception:
            ans = None
    if ans is None:
        try:
            import sympy as _sp
            from sympy.parsing.sympy_parser import parse_expr, standard_transformations, implicit_multiplication_application, convert_xor, rationalize
            x = _sp.Symbol("x")
            ex = parse_expr(e, transformations=standard_transformations + (implicit_multiplication_application, convert_xor, rationalize), local_dict={"x": x})
            res = _sp.diff(ex, x) if op == "diff" else _sp.integrate(ex, x)
            ans = _clean_math(str(res), op)
        except Exception:
            ans = None
    if ans is None and simple:
        ans = _poly_calc(op, e)
    return f"{_to_sup(ans)}이에요." if ans else None


def _clean_math(s, op):
    s = s.replace("**", "^")
    s = _re.sub(r"(?<=\d)\*(?=[a-zA-Z(])", "", s)
    s = _re.sub(r"\*(?=\()", "", s).replace("*", " ")
    s = _re.sub(r"\batan\b", "arctan", s); s = _re.sub(r"\basin\b", "arcsin", s); s = _re.sub(r"\bacos\b", "arccos", s)
    s = _re.sub(r"\s*\+\s*C\s*$", "", s)
    return s + (" + C" if op == "integral" else "")


def _math_equal(a, b):
    """두 식이 같은지(적분은 상수 차이 무시) 확인. 확인 못 하면 None."""
    try:
        import sympy as _sp
        from sympy.parsing.sympy_parser import parse_expr, standard_transformations, implicit_multiplication_application, convert_xor, rationalize
        tr = standard_transformations + (implicit_multiplication_application, convert_xor, rationalize)
        def P(t):
            t = _norm_expr(t.replace("이에요.", "").replace("예요.", ""))
            t = _re.sub(r"\s*\+\s*C\s*$", "", t.strip())
            t = _re.sub(r"\barc(sin|cos|tan)\b", r"a\1", t)
            return parse_expr(t, transformations=tr, local_dict={"x": _sp.Symbol("x")})
        d = _sp.simplify(P(a) - P(b))
        return _sp.Symbol("x") not in d.free_symbols
    except Exception:
        return None


def verify_calculus(q, model_ans):
    """모델 답을 미적분 계산기(API → sympy)로 검산해요. 틀리면 계산기 답으로 바꿔요."""
    try:
        pr = _calculus_parse(q)
    except Exception:
        pr = None
    if pr is None: return model_ans
    try:
        ref = calculus_answer(q)
    except Exception:
        ref = None
    if not ref: return model_ans
    eq = _math_equal(model_ans, ref)
    return model_ans if eq else ref


def calc_answer(q):
    """간단한 산수는 계산기로 정확하게 답해요. 산수가 아니면 None."""
    # 미적분 계산기는 꺼 둠 (모델이 직접 답해요). 다시 켜려면 calculus_answer(q) 호출을 되살리세요.
    t = q.strip()
    mf = _re.fullmatch(r"\s*(\d{1,6})\s*(?:팩토리얼|팩토리알|!)\s*(?:은|는|이|가|을|를|얼마|몇|야|이야|일까|인가요|계산|해줘|해 줘|답|=|\?|요|\.|\s)*", t)
    if mf:
        n = int(mf.group(1))
        if n > 100000: return None
        import math as _m
        return f"{_m.factorial(n)}이에요."
    for a, b in (("곱하기", "*"), ("더하기", "+"), ("빼기", "-"), ("나누기", "/"), ("×", "*"), ("÷", "/"), ("x", "*"), ("X", "*"), ("^", "**"), (",", "")):
        t = t.replace(a, b)
    t = _re.sub(r"(은|는|이|가|을|를|얼마|몇|야|이야|일까|인가요|계산|해줘|해 줘|답|=|\?|요|\.)", " ", t).strip()
    if not t or not _re.fullmatch(r"[0-9+\-*/(). %]+", t) or not _re.search(r"[0-9]\s*[-+*/%]", t):
        return None
    ops = {_ast.Add: _op.add, _ast.Sub: _op.sub, _ast.Mult: _op.mul, _ast.Div: _op.truediv, _ast.Mod: _op.mod, _ast.Pow: _op.pow, _ast.USub: _op.neg, _ast.UAdd: _op.pos}
    def ev(n):
        if isinstance(n, _ast.Expression): return ev(n.body)
        if isinstance(n, _ast.Constant) and isinstance(n.value, (int, float)): return n.value
        if isinstance(n, _ast.BinOp) and type(n.op) in ops:
            l, r = ev(n.left), ev(n.right)
            if isinstance(n.op, _ast.Pow) and (abs(r) > 1000 or (isinstance(l, int) and abs(l) > 1 and abs(r) * len(str(abs(l))) > 3000)): raise ValueError
            if isinstance(n.op, _ast.Div):
                if r == 0: raise ValueError
                if isinstance(l, int) and isinstance(r, int) and l % r == 0: return l // r
                return _Fr(l, r)
            return ops[type(n.op)](l, r)
        if isinstance(n, _ast.UnaryOp) and type(n.op) in ops: return ops[type(n.op)](ev(n.operand))
        raise ValueError
    try:
        v = ev(_ast.parse(t, mode="eval"))
    except Exception:
        return None
    if isinstance(v, _Fr):
        v = v.numerator // v.denominator if v.denominator == 1 else _fmt_frac(v)
    elif isinstance(v, float):
        v = int(v) if v == int(v) else round(v, 6)
    return f"{v}이에요."


def answer_question(model, stoi, itos, device, q, g):
    prompt = f"질문: {q}\n답:"
    ids = [stoi[c] if c in stoi else stoi[UNK] for c in prompt] if UNK in stoi else [stoi[c] for c in prompt if c in stoi]
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(idx, g.tokens, g.temperature, g.top_k)
    ans = decode(out[0, len(ids):].tolist(), itos)
    for s in ("\n질문:", "\n\n"):  # 답이 끝나는 곳에서 자르기
        if s in ans:
            ans = ans.split(s)[0]
    return ans.strip()


# ------------------------------------------------------------------ 웹 페이지 (localhost:1000)
PROGRESS_HTML = r"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>미니 GPT · 학습 현황</title>
<style>
:root{--bg:#efe6d6;--bg2:#f6f0e4;--card:#fbf8f1;--line:#e3d8c4;--ink:#2d2620;--sub:#8a7c6a;--accent:#b4693a;--accent2:#d99a6c;--ok:#5f8a5a;--bad:#b5483a;--shadow:0 1px 2px rgba(80,60,30,.06),0 12px 32px -12px rgba(80,60,30,.18)}
*{box-sizing:border-box}
html,body{margin:0;min-height:100%}
body{background:radial-gradient(1200px 600px at 80% -10%,#f8f1e4 0,transparent 60%),var(--bg);color:var(--ink);font-family:"Pretendard","Noto Sans KR","Malgun Gothic","Apple SD Gothic Neo",system-ui,sans-serif;-webkit-font-smoothing:antialiased;display:flex;justify-content:center}
.wrap{width:100%;max-width:880px;padding:44px 22px 60px}
header{display:flex;align-items:center;justify-content:space-between;margin-bottom:28px}
.brand{display:flex;align-items:center;gap:12px}
.logo{width:40px;height:40px;border-radius:12px;background:linear-gradient(135deg,var(--accent),var(--accent2));display:grid;place-items:center;color:#fff;font-weight:700;font-size:18px;box-shadow:0 6px 16px -6px rgba(180,105,58,.7)}
h1{font-family:"Noto Serif KR",Georgia,serif;font-size:22px;margin:0;letter-spacing:-.02em}
.pill{display:inline-flex;align-items:center;gap:8px;padding:7px 14px;border-radius:999px;background:var(--card);border:1px solid var(--line);font-size:13px;color:var(--sub)}
.dot{width:8px;height:8px;border-radius:50%;background:var(--sub)}
.dot.live{background:var(--ok);box-shadow:0 0 0 0 rgba(95,138,90,.6);animation:pulse 1.8s infinite}
.dot.off{background:var(--bad)}
@keyframes pulse{70%{box-shadow:0 0 0 8px rgba(95,138,90,0)}100%{box-shadow:0 0 0 0 rgba(95,138,90,0)}}
.hero{background:var(--card);border:1px solid var(--line);border-radius:28px;padding:36px;box-shadow:var(--shadow);display:grid;grid-template-columns:auto 1fr;gap:36px;align-items:center}
.ring{position:relative;width:190px;height:190px}
.ring svg{transform:rotate(-90deg)}
.ring .tr{stroke:#ece2cf}.ring .fg{stroke:url(#g);stroke-linecap:round;transition:stroke-dashoffset .6s ease}
.ring .mid{position:absolute;inset:0;display:grid;place-content:center;text-align:center}
.ring .pct{font-family:"Noto Serif KR",Georgia,serif;font-size:42px;font-weight:700;letter-spacing:-.03em}
.ring .sm{font-size:12px;color:var(--sub);margin-top:2px}
.label{font-size:13px;color:var(--sub);letter-spacing:.02em}
.eta{font-family:"Noto Serif KR",Georgia,serif;font-size:56px;font-weight:700;letter-spacing:-.03em;font-variant-numeric:tabular-nums;margin:6px 0 16px;line-height:1.05}
.bar{height:10px;background:#ece2cf;border-radius:999px;overflow:hidden}
.fill{height:100%;width:0;background:linear-gradient(90deg,var(--accent),var(--accent2));border-radius:999px;transition:width .6s ease}
.row{display:flex;justify-content:space-between;color:var(--sub);font-size:13px;margin-top:10px;font-variant-numeric:tabular-nums}
.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin-top:16px}
.stat{background:var(--card);border:1px solid var(--line);border-radius:20px;padding:18px 20px;box-shadow:var(--shadow)}
.stat .k{font-size:12px;color:var(--sub)}
.stat b{display:block;font-family:"Noto Serif KR",Georgia,serif;font-size:24px;margin-top:6px;font-variant-numeric:tabular-nums;letter-spacing:-.02em}
.card{background:var(--card);border:1px solid var(--line);border-radius:24px;padding:24px;margin-top:16px;box-shadow:var(--shadow)}
.card h2{font-size:14px;margin:0 0 12px;color:var(--sub);font-weight:600;letter-spacing:.02em}
#chart{width:100%;height:120px;display:block}
pre{white-space:pre-wrap;word-break:break-word;background:var(--bg2);border:1px solid var(--line);border-radius:14px;padding:14px 16px;font:13.5px/1.7 "Noto Sans KR",system-ui,sans-serif;margin:0;max-height:200px;overflow:auto;color:#4a4036}
.cta{display:flex;justify-content:center;margin-top:26px}
a.btn{display:inline-flex;align-items:center;gap:10px;background:var(--ink);color:#f7f1e6;text-decoration:none;padding:15px 28px;border-radius:999px;font-weight:600;font-size:15px;box-shadow:0 14px 30px -12px rgba(45,38,32,.6);transition:transform .15s,box-shadow .15s}
a.btn:hover{transform:translateY(-2px);box-shadow:0 18px 34px -12px rgba(45,38,32,.7)}
@media(max-width:700px){.hero{grid-template-columns:1fr;justify-items:center;text-align:center;padding:28px}.grid{grid-template-columns:repeat(2,1fr)}.eta{font-size:44px}}
</style></head><body><div class="wrap">
<header>
 <div class="brand"><div class="logo">G</div><h1>미니 GPT</h1></div>
 <div class="pill"><span class="dot" id="dot"></span><span id="phase">연결 중…</span></div>
</header>
<section class="hero">
 <div class="ring">
  <svg width="190" height="190" viewBox="0 0 190 190"><defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#b4693a"/><stop offset="1" stop-color="#e0a878"/></linearGradient></defs>
   <circle class="tr" cx="95" cy="95" r="82" fill="none" stroke-width="14"/>
   <circle class="fg" id="arc" cx="95" cy="95" r="82" fill="none" stroke-width="14" stroke-dasharray="515.2" stroke-dashoffset="515.2"/></svg>
  <div class="mid"><div class="pct" id="pct">0%</div><div class="sm" id="iters">0 / 0</div></div>
 </div>
 <div>
  <div class="label" id="etalabel">남은 시간</div>
  <div class="eta" id="eta">--분 --초</div>
  <div class="bar"><div class="fill" id="fill"></div></div>
  <div class="row"><span id="elapsedRow">지난 시간 -</span><span id="speedRow">1번에 -</span></div>
 </div>
</section>
<section class="grid">
 <div class="stat"><div class="k">학습 손실</div><b id="loss">-</b></div>
 <div class="stat"><div class="k">검증 손실</div><b id="val">-</b></div>
 <div class="stat"><div class="k">지난 시간</div><b id="elapsed">-</b></div>
 <div class="stat"><div class="k">1번 학습</div><b id="speed">-</b></div>
</section>
<section class="card"><h2>검증 손실 변화</h2><svg id="chart" viewBox="0 0 800 120" preserveAspectRatio="none"></svg></section>
<section class="card"><h2>지금 모델이 쓴 글</h2><pre id="sample">아직 없어요</pre></section>
<div class="cta"><a class="btn" href="/playground">💬 플레이그라운드에서 대화하기 →</a></div>
</div>
<script>
const $=id=>document.getElementById(id);
let last=null,lastAt=0,offline=false,hist=[];
const fmt=s=>{s=Math.max(0,Math.round(s));const h=Math.floor(s/3600),m=Math.floor(s%3600/60),r=s%60;return (h?h+'시간 ':'')+(m||h?m+'분 ':'')+r+'초';};
const PH={loading:'준비 중',training:'학습 중',done:'학습 완료',ready:'모델 준비 완료'};
function chart(){
 const el=$('chart');if(hist.length<2){el.innerHTML='<text x="400" y="66" text-anchor="middle" fill="#a89a85" font-size="14">검증이 몇 번 쌓이면 그래프가 보여요</text>';return;}
 const mn=Math.min(...hist),mx=Math.max(...hist),pad=(mx-mn||1)*.15,lo=mn-pad,hi=mx+pad;
 const pts=hist.map((v,i)=>[i/(hist.length-1)*780+10,110-(v-lo)/(hi-lo)*100]);
 const d=pts.map((p,i)=>(i?'L':'M')+p[0].toFixed(1)+' '+p[1].toFixed(1)).join(' ');
 el.innerHTML='<defs><linearGradient id="a" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#b4693a" stop-opacity=".25"/><stop offset="1" stop-color="#b4693a" stop-opacity="0"/></linearGradient></defs><path d="'+d+' L790 120 L10 120Z" fill="url(#a)"/><path d="'+d+'" fill="none" stroke="#b4693a" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round" vector-effect="non-scaling-stroke"/>'+pts.map(p=>'<circle cx="'+p[0]+'" cy="'+p[1]+'" r="3.5" fill="#fbf8f1" stroke="#b4693a" stroke-width="2" vector-effect="non-scaling-stroke"/>').join('');
}
function render(){
 if(!last)return;const s=last,live=s.phase==='training'&&!offline,dt=(Date.now()-lastAt)/1000;
 if(!offline){$('phase').textContent=PH[s.phase]||s.phase;$('dot').className='dot'+(live?' live':'');}
 const eta=s.phase==='training'?fmt(live?s.eta-dt:s.eta):(s.phase==='loading'?'--분 --초':'0초');
 $('eta').textContent=eta;
 $('etalabel').textContent=s.phase==='training'?'남은 시간':(s.phase==='loading'?'준비 중':'완료');
 const pct=s.total?Math.min(100,s.iter/s.total*100):(s.phase==='training'?0:100);
 $('fill').style.width=pct+'%';$('pct').textContent=Math.round(pct)+'%';$('arc').style.strokeDashoffset=515.2*(1-pct/100);
 $('iters').textContent=s.iter+' / '+s.total+' 번';
 const el=fmt(live?s.elapsed+dt:s.elapsed);
 $('elapsed').textContent=el;$('elapsedRow').textContent='지난 시간 '+el;
 const sp=s.sec_per_iter?s.sec_per_iter.toFixed(2)+'초':'-';
 $('speed').textContent=sp;$('speedRow').textContent='1번에 '+sp;
 $('loss').textContent=s.loss!=null?s.loss.toFixed(3):'-';
 $('val').textContent=s.val!=null?s.val.toFixed(3):'-';
 if(s.sample)$('sample').textContent=s.sample;
 document.title=(s.phase==='training'?Math.round(pct)+'% · ':'')+'미니 GPT 학습';
}
async function poll(){
 try{const r=await fetch('/status',{cache:'no-store'});last=await r.json();lastAt=Date.now();offline=false;
  if(last.val!=null&&(hist.length===0||hist[hist.length-1]!==last.val)){hist.push(last.val);if(hist.length>60)hist.shift();chart();}}
 catch(e){offline=true;$('phase').textContent='서버와 연결이 끊겼어요';$('dot').className='dot off';}
}
chart();poll();setInterval(poll,2000);setInterval(render,250);
</script></body></html>
"""

PLAYGROUND_HTML = r"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>미니 GPT · 플레이그라운드</title>
<style>
:root{--bg:#efe6d6;--bg2:#f6f0e4;--card:#fbf8f1;--line:#e3d8c4;--ink:#2d2620;--sub:#8a7c6a;--accent:#b4693a;--accent2:#d99a6c;--ok:#5f8a5a;--warn:#c28a2e;--bad:#b5483a;--shadow:0 1px 2px rgba(80,60,30,.06),0 12px 32px -12px rgba(80,60,30,.18)}
*{box-sizing:border-box}
html,body{height:100%;margin:0}
body{background:radial-gradient(1200px 600px at 80% -10%,#f8f1e4 0,transparent 60%),var(--bg);color:var(--ink);font-family:"Pretendard","Noto Sans KR","Malgun Gothic","Apple SD Gothic Neo",system-ui,sans-serif;-webkit-font-smoothing:antialiased;display:flex;justify-content:center}
.app{width:100%;max-width:820px;height:100%;display:flex;flex-direction:column;padding:0 18px}
header{display:flex;align-items:center;gap:12px;padding:22px 2px 16px}
.logo{width:38px;height:38px;border-radius:12px;background:linear-gradient(135deg,var(--accent),var(--accent2));display:grid;place-items:center;color:#fff;font-weight:700;font-size:17px;box-shadow:0 6px 16px -6px rgba(180,105,58,.7)}
header h1{font-family:"Noto Serif KR",Georgia,serif;font-size:20px;margin:0;flex:1;letter-spacing:-.02em}
.pill{display:inline-flex;align-items:center;gap:8px;padding:7px 13px;border-radius:999px;background:var(--card);border:1px solid var(--line);font-size:12.5px;color:var(--sub)}
.dot{width:8px;height:8px;border-radius:50%;background:var(--bad)}
.dot.on{background:var(--ok)}.dot.warn{background:var(--warn)}
.ghost{background:var(--card);border:1px solid var(--line);color:var(--sub);border-radius:999px;padding:7px 14px;font-size:12.5px;cursor:pointer;text-decoration:none;font-family:inherit}
.ghost:hover{color:var(--ink);border-color:#d5c7ad}
#log{flex:1;overflow-y:auto;padding:14px 2px 22px;display:flex;flex-direction:column;gap:16px;scroll-behavior:smooth}
#log::-webkit-scrollbar{width:8px}#log::-webkit-scrollbar-thumb{background:#dccfb7;border-radius:8px}
.empty{margin:auto;text-align:center;max-width:460px}
.empty .orb{width:76px;height:76px;margin:0 auto 18px;border-radius:50%;background:radial-gradient(circle at 30% 30%,#f1c9a3,var(--accent) 70%);box-shadow:0 18px 40px -14px rgba(180,105,58,.7)}
.empty h2{font-family:"Noto Serif KR",Georgia,serif;font-size:26px;margin:0 0 8px;letter-spacing:-.02em}
.empty p{margin:0;color:var(--sub);font-size:14.5px;line-height:1.6}
.chips{display:flex;gap:9px;flex-wrap:wrap;justify-content:center;margin-top:22px}
.chip{background:var(--card);border:1px solid var(--line);color:var(--ink);border-radius:999px;padding:9px 15px;cursor:pointer;font-size:13.5px;font-family:inherit;transition:transform .12s,box-shadow .12s}
.chip:hover{transform:translateY(-2px);box-shadow:var(--shadow)}
.row{display:flex;gap:10px;align-items:flex-end;animation:in .25s ease}
.row.me{justify-content:flex-end}
@keyframes in{from{opacity:0;transform:translateY(6px)}to{opacity:1;transform:none}}
.av{width:30px;height:30px;border-radius:10px;flex:none;background:linear-gradient(135deg,var(--accent),var(--accent2));color:#fff;display:grid;place-items:center;font-size:13px;font-weight:700}
.msg{max-width:78%;padding:12px 16px;border-radius:20px;white-space:pre-wrap;word-break:break-word;line-height:1.65;font-size:15px}
.me .msg{background:var(--ink);color:#f7f1e6;border-bottom-right-radius:6px}
.ai .msg{background:var(--card);border:1px solid var(--line);border-bottom-left-radius:6px;box-shadow:var(--shadow)}
.ai.err .msg{border-color:#e4b4a8;color:var(--bad)}
.typing span{display:inline-block;width:7px;height:7px;margin:0 2px;border-radius:50%;background:#b8a88f;animation:b 1s infinite}
.typing span:nth-child(2){animation-delay:.15s}.typing span:nth-child(3){animation-delay:.3s}
@keyframes b{0%,60%,100%{transform:translateY(0);opacity:.4}30%{transform:translateY(-5px);opacity:1}}
form{display:flex;gap:10px;align-items:flex-end;background:var(--card);border:1px solid var(--line);border-radius:26px;padding:8px 8px 8px 20px;box-shadow:var(--shadow);margin:6px 0 22px}
form:focus-within{border-color:var(--accent2)}
#q{flex:1;border:0;outline:0;background:transparent;font-size:15px;line-height:1.5;color:var(--ink);resize:none;max-height:140px;padding:9px 0;font-family:inherit}
#q::placeholder{color:#b3a48e}
#send{width:42px;height:42px;border:0;border-radius:50%;background:var(--ink);color:#f7f1e6;cursor:pointer;font-size:18px;display:grid;place-items:center;transition:transform .12s}
#send:hover{transform:scale(1.06)}#send:disabled{opacity:.4;cursor:not-allowed;transform:none}
.hint{text-align:center;color:#b3a48e;font-size:12px;margin:-12px 0 14px}
</style></head><body>
<div class="app">
<header>
 <div class="logo">G</div><h1>미니 GPT</h1>
 <span class="pill"><span class="dot" id="dot"></span><span id="status">연결 확인 중…</span></span>
 <a class="ghost" href="/">학습 현황</a>
 <button class="ghost" id="clear" type="button">새 대화</button>
</header>
<div id="log"></div>
<form id="form" autocomplete="off">
 <textarea id="q" rows="1" placeholder="무엇이든 물어보세요" autofocus></textarea>
 <button id="send" type="submit" aria-label="보내기">↑</button>
</form>
<div class="hint">Enter로 보내기 · Shift+Enter로 줄바꿈</div>
</div>
<script>
const $=id=>document.getElementById(id);
const EX=['안녕하세요','태양계에서 제일 큰 행성이 뭐야?','대한민국의 수도는?','7 곱하기 8는?','GPT가 뭐예요?'];
function showEmpty(){
 $('log').innerHTML='<div class="empty" id="empty"><div class="orb"></div><h2>무엇이 궁금하세요?</h2><p>제가 직접 학습한 작은 언어모델이에요.<br>아래 예시를 눌러 보거나 직접 물어보세요.</p><div class="chips"></div></div>';
 const c=$('log').querySelector('.chips');
 EX.forEach(t=>{const b=document.createElement('button');b.className='chip';b.type='button';b.textContent=t;b.onclick=()=>{$('q').value=t;$('form').requestSubmit();};c.appendChild(b);});
}
function setStatus(cls,text){$('dot').className='dot '+cls;$('status').textContent=text;}
async function ping(){
 try{const s=await(await fetch('/status',{cache:'no-store'})).json();
  if(s.phase==='training'){const p=s.total?Math.floor(s.iter/s.total*100):0;setStatus('warn','학습 중 '+p+'% · 답이 서툴 수 있어요');}
  else if(s.phase==='loading')setStatus('warn','모델 준비 중');
  else setStatus('on','모델 연결됨');
 }catch(e){setStatus('','서버 꺼짐');}
}
function add(text,cls){
 const e=$('empty');if(e)e.remove();
 const r=document.createElement('div');r.className='row '+cls;
 if(cls.startsWith('ai')){const a=document.createElement('div');a.className='av';a.textContent='G';r.appendChild(a);}
 const d=document.createElement('div');d.className='msg';d.textContent=text;r.appendChild(d);
 $('log').appendChild(r);$('log').scrollTop=$('log').scrollHeight;return r;
}
function addTyping(){
 const e=$('empty');if(e)e.remove();
 const r=document.createElement('div');r.className='row ai';
 r.innerHTML='<div class="av">G</div><div class="msg typing"><span></span><span></span><span></span></div>';
 $('log').appendChild(r);$('log').scrollTop=$('log').scrollHeight;return r;
}
$('q').addEventListener('input',function(){this.style.height='auto';this.style.height=Math.min(this.scrollHeight,140)+'px';});
$('q').addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing){e.preventDefault();$('form').requestSubmit();}});
$('form').addEventListener('submit',async e=>{
 e.preventDefault();const q=$('q').value.trim();if(!q)return;
 $('q').value='';$('q').style.height='auto';$('send').disabled=true;add(q,'me');const t=addTyping();
 try{
  const r=await fetch('/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:q})});
  const j=await r.json();t.remove();
  if(!r.ok)throw new Error(j.error||('서버 오류 '+r.status));
  add(j.answer||'(답을 만들지 못했어요. 질문을 조금 바꿔 보세요.)','ai');
 }catch(err){t.remove();add('답을 받지 못했어요.\n'+err.message,'ai err');}
 $('send').disabled=false;$('q').focus();
});
$('clear').onclick=showEmpty;
showEmpty();ping();setInterval(ping,3000);
</script></body></html>
"""


def load_page(filename, default_html):
    """같은 폴더에 progress.html / playground.html 이 있으면 그걸 보여줘요 (디자인을 직접 바꿀 수 있어요).
    파일을 고치고 브라우저 새로고침만 하면 바로 반영돼요. 파일이 없으면 기본 디자인."""
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), filename)
    try:
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                return f.read()
    except OSError:
        pass
    return default_html


class WebApp:
    """localhost:1000 — /  학습 현황 · /playground  질문하기 · /status  JSON · /ask  POST"""

    def __init__(self, port, open_browser=True):
        self.port, self.open_browser = port, open_browser
        self.lock = threading.RLock()  # 학습과 질문이 모델을 동시에 쓰지 않도록
        self.status = dict(phase="loading", iter=0, total=0, elapsed=0.0, eta=0.0,
                           sec_per_iter=0.0, loss=None, val=None, sample="")
        self.model = self.stoi = self.itos = self.device = None
        self.gen = SimpleNamespace(tokens=200, temperature=0.5, top_k=20)
        self.answer_fn = None

    def ask(self, q):
        c = calc_answer(q)
        if c is not None:
            return c
        # 미분/적분 질문은 계산기(API → sympy → 내장)가 바로 답하고 모델은 건너뛰어요. 계산을 못 하면 모델이 답해요.
        try:
            r = calculus_answer(q)
        except Exception:
            r = None
        if r:
            return r
        return self._model_ask(q)

    def _model_ask(self, q):
        if self.answer_fn is not None:  # v2(minigpt2.py)는 자기 방식으로 답해요
            with self.lock:
                return self.answer_fn(q)
        if self.model is None:
            raise RuntimeError("모델이 아직 준비되지 않았어요")
        with self.lock:
            was_training = self.model.training
            ans = answer_question(self.model, self.stoi, self.itos, self.device, q, self.gen)
            if was_training:
                self.model.train()
        return ans

    def start(self):
        app = self

        class Handler(BaseHTTPRequestHandler):
            def _send(self, code, body, ctype):
                body = body.encode("utf-8") if isinstance(body, str) else body
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _json(self, code, obj):
                self._send(code, json.dumps(obj, ensure_ascii=False), "application/json; charset=utf-8")

            def do_OPTIONS(self):
                self._send(204, b"", "text/plain")

            def do_GET(self):
                path = self.path.split("?")[0].rstrip("/") or "/"
                if path == "/" and os.environ.get("MINIGPT_HOST"):  # 공개 서버(Space)에서는 첫 화면이 바로 playground
                    self._send(200, load_page("playground.html", PLAYGROUND_HTML), "text/html; charset=utf-8")
                elif path == "/":
                    self._send(200, load_page("progress.html", PROGRESS_HTML), "text/html; charset=utf-8")
                elif path == "/playground":
                    self._send(200, load_page("playground.html", PLAYGROUND_HTML), "text/html; charset=utf-8")
                elif path == "/status":
                    self._json(200, dict(app.status))
                elif path == "/health":
                    self._json(200, {"ok": True})
                else:
                    self._json(404, {"error": "없는 주소예요. / 또는 /playground 로 가세요."})

            def do_POST(self):
                if self.path.split("?")[0].rstrip("/") != "/ask":
                    return self._json(404, {"error": "없는 주소예요"})
                try:
                    n = int(self.headers.get("Content-Length", 0))
                    q = json.loads(self.rfile.read(n).decode("utf-8")).get("question", "").strip()
                    if not q:
                        return self._json(400, {"error": "질문이 비어 있어요"})
                    self._json(200, {"answer": app.ask(q[-300:])})
                except Exception as e:  # noqa: BLE001
                    self._json(500, {"error": str(e)})

            def log_message(self, fmt, *args):
                pass  # 현황 페이지가 2초마다 요청하므로 로그는 조용히

        try:
            srv = ThreadingHTTPServer((os.environ.get("MINIGPT_HOST", "127.0.0.1"), self.port), Handler)
        except OSError as e:
            print(f"⚠ localhost:{self.port} 를 열 수 없어요 ({e}). --port 8000 처럼 다른 번호를 써 보세요.")
            return False
        srv.daemon_threads = True
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        print(f"🌐 학습 현황:      http://localhost:{self.port}")
        print(f"💬 플레이그라운드: http://localhost:{self.port}/playground")
        if self.open_browser:  # 브라우저 자동으로 열기
            url = f"http://localhost:{self.port}" + ("/playground" if self.status["phase"] == "ready" else "")
            threading.Timer(1.0, lambda: webbrowser.open(url)).start()
        return True


def wait_forever(msg):
    print(msg)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n종료")


# ------------------------------------------------------------------ 학습
def train(a):
    device = pick_device(a.device)
    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    ckpt_path = os.path.join(a.out, "ckpt.pt")
    web = WebApp(a.port, not a.no_browser) if a.port else None
    web_on = web.start() if web else False

    with open(a.data, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    # 글자 → 코드포인트 배열 (100MB도 빠르게)
    cps = np.frombuffer(text.encode("utf-32-le"), dtype=np.uint32)
    del text
    ckpt = torch.load(ckpt_path, map_location=device) if a.resume and os.path.exists(ckpt_path) else None
    if ckpt:  # 이어서 학습: 이전 설정과 글자 목록을 그대로 사용
        cfg, chars = ckpt["config"], ckpt["chars"]
    else:
        cfg = dict(PRESETS[a.size])
        if a.block_size:
            cfg["block_size"] = a.block_size
        cfg["dropout"] = a.dropout
        uniq, cnt = np.unique(cps, return_counts=True)
        keep = [chr(u) for u, c in zip(uniq.tolist(), cnt.tolist()) if c >= a.min_char_count]
        chars = sorted(set(keep) | {UNK})
        print(f"글자 종류 {len(uniq):,}개 중 {a.min_char_count}번 이상 나온 {len(chars):,}개 사용 (나머지는 '{UNK}')")
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for c, i in stoi.items()}
    cfg["vocab_size"] = len(chars)
    lut = np.full(0x110000, stoi.get(UNK, 0), dtype=np.int64)
    for c, i in stoi.items():
        lut[ord(c)] = i
    data = torch.from_numpy(lut[cps])
    del cps, lut
    n_val = max(int(len(data) * 0.1), cfg["block_size"] + 2)
    train_data, val_data = data[:-n_val], data[-n_val:]
    if len(train_data) <= cfg["block_size"] + 1:
        raise SystemExit(f"데이터가 너무 짧아요 ({len(data):,}글자). 더 긴 글을 넣어 주세요.")
    print(f"데이터 {len(data):,}글자 · 글자 종류 {len(chars)}개 · 장치 {device}")

    model = GPT(**cfg).to(device)
    print(f"모델 {a.size if not ckpt else '(이어서)'} · 파라미터 {count_params(model) / 1e6:.2f}M")
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
        lr=a.lr, betas=(0.9, 0.95))
    start_iter, best_val = 0, float("inf")
    if ckpt:
        model.load_state_dict(ckpt["model"])
        if "opt" in ckpt:
            opt.load_state_dict(ckpt["opt"])
        start_iter, best_val = ckpt["iter"] + 1, ckpt["best_val"]
        print(f"{start_iter}번째 반복부터 이어서 학습해요.")

    lock = web.lock if web else threading.RLock()
    if web:
        web.model, web.stoi, web.itos, web.device = model, stoi, itos, device
        web.status.update(phase="training", iter=start_iter, total=a.iters)

    use_cuda = device == "cuda"
    use_bf16 = use_cuda and torch.cuda.get_device_capability()[0] >= 8  # A100 등
    use_fp16 = use_cuda and not use_bf16  # T4(Colab 무료) 등
    amp = (torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16
           else torch.autocast("cuda", dtype=torch.float16) if use_fp16 else nullcontext())
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=use_fp16)

    def lr_at(it):  # 워밍업 후 코사인 감소
        if it < a.warmup:
            return a.lr * (it + 1) / a.warmup
        if it >= a.iters:
            return a.lr * 0.1
        r = (it - a.warmup) / max(1, a.iters - a.warmup)
        return a.lr * 0.1 + 0.5 * (1 + math.cos(math.pi * r)) * (a.lr * 0.9)

    @torch.no_grad()
    def estimate():
        model.eval()
        out = {}
        for name, d in (("train", train_data), ("val", val_data)):
            losses = []
            for _ in range(a.eval_batches):
                x, y = get_batch(d, a.batch, cfg["block_size"], device)
                with amp:
                    losses.append(model(x, y)[1].item())
            out[name] = sum(losses) / len(losses)
        model.train()
        return out

    def sample(n=200):
        start = torch.zeros((1, 1), dtype=torch.long, device=device)
        text_out = decode(model.generate(start, n)[0].tolist(), itos)
        model.train()
        return text_out

    model.train()
    t0 = time.time()
    if a.minutes:
        print(f"⏱ {a.minutes}분 동안 학습해요. 처음 몇 번 돌려 보고 반복 횟수를 정해요.")
    it = start_iter
    while it <= a.iters:
        if a.minutes and it == start_iter + 30:  # 속도를 재서 시간 안에 끝나게 반복 횟수 정하기
            rate = (time.time() - t0) / 30
            evals_cost = 1.0 + (a.eval_batches * 2 * 0.5 + 1.5) / max(a.eval_every, 1)  # 평가 시간 여유
            a.iters = it + max(1, int((a.minutes * 60 - (time.time() - t0)) / (rate * evals_cost)))
            print(f"  ↳ 1번에 {rate:.3f}초 → 총 {a.iters}번 학습해요")
            if web:
                web.status.update(total=a.iters)
        if a.minutes and time.time() - t0 > a.minutes * 60 + 60 and it < a.iters:
            a.iters = it  # 시간이 넘으면 바로 마무리
        for g in opt.param_groups:
            g["lr"] = lr_at(it)

        if it % a.eval_every == 0 or it == a.iters:
            with lock:
                L = estimate()
                smp = sample()
            elapsed = time.time() - t0
            done = it - start_iter
            eta = elapsed / done * (a.iters - it) if done else 0
            print(f"[{it}/{a.iters}] train {L['train']:.3f} · val {L['val']:.3f} · "
                  f"경과 {elapsed / 60:.1f}분 · 남은 시간 약 {eta / 60:.1f}분")
            if a.minutes and it > start_iter + 30 and it < a.iters:  # 실제 속도로 다시 맞추기
                per = (time.time() - t0) / (it - start_iter)
                a.iters = max(it + 1, it + int((a.minutes * 60 - (time.time() - t0)) / per))
                if web:
                    web.status.update(total=a.iters)
            if web:
                web.status.update(val=round(L["val"], 4), sample=smp)
            if L["val"] < best_val:
                best_val = L["val"]
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "config": cfg,
                            "chars": chars, "iter": it, "best_val": best_val}, ckpt_path)
                print(f"  ↳ 저장 완료: {ckpt_path}")
            if it % (a.eval_every * 5) == 0 or it == a.iters:
                print("  ─ 샘플 ─\n" + smp + "\n  ────────")
        if it == a.iters:
            break

        with lock:
            model.train()
            step_loss = 0.0
            for _ in range(a.accum):
                x, y = get_batch(train_data, a.batch, cfg["block_size"], device)
                with amp:
                    loss = model(x, y)[1] / a.accum
                scaler.scale(loss).backward()
                step_loss += loss.item()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
        it += 1

        if web:  # 남은 시간: 지금까지 평균 속도로 계산
            elapsed = time.time() - t0
            rate = elapsed / (it - start_iter)
            eta = max(0.0, a.minutes * 60 - elapsed) if a.minutes and it > start_iter + 30 else rate * (a.iters - it)
            web.status.update(iter=it, elapsed=round(elapsed, 1), sec_per_iter=round(rate, 3),
                              eta=round(eta, 1), loss=round(step_loss, 4))

    print(f"끝! 가장 좋았던 val loss: {best_val:.3f}")
    if web:
        with lock:  # 가장 좋았던 모델로 바꿔서 답하기
            model.load_state_dict(torch.load(ckpt_path, map_location=device)["model"])
            model.eval()
        web.status.update(phase="done", iter=a.iters, eta=0.0, elapsed=round(time.time() - t0, 1))
    if web_on:
        wait_forever(f"계속 http://localhost:{a.port}/playground 에서 질문할 수 있어요. (끝내려면 Ctrl+C)")


# ------------------------------------------------------------------ 글쓰기 / 대화 / 서버
def load_for_chat(a):
    device = pick_device(a.device)
    ckpt = torch.load(os.path.join(a.out, "ckpt.pt"), map_location=device)
    cfg, chars = ckpt["config"], ckpt["chars"]
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for c, i in stoi.items()}
    model = GPT(**cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, stoi, itos, device


def generate(a):
    model, stoi, itos, device = load_for_chat(a)
    ids = [stoi[c] for c in a.prompt if c in stoi]
    if len(ids) < len(a.prompt):
        print("(학습 데이터에 없던 글자는 뺐어요)")
    if not ids:
        ids = [0]
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(idx, a.tokens, a.temperature, a.top_k)
    print(decode(out[0].tolist(), itos))


def chat(a):
    model, stoi, itos, device = load_for_chat(a)
    print("질문을 입력하세요. (끝내려면 빈 줄 또는 Ctrl+C)")
    while True:
        try:
            q = input("\n질문> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            break
        print("답> " + answer_question(model, stoi, itos, device, q, a))


def serve(a):
    web = WebApp(a.port, not a.no_browser)
    web.model, web.stoi, web.itos, web.device = load_for_chat(a)
    web.gen = SimpleNamespace(tokens=a.tokens, temperature=a.temperature, top_k=a.top_k)
    web.status.update(phase="ready")
    if web.start():
        wait_forever("서버 시작! 브라우저에서 위 주소를 열어 보세요. (끝내려면 Ctrl+C)")


# ------------------------------------------------------------------ 실행
def main():
    p = argparse.ArgumentParser(description="글 쓰는 작은 언어모델 학습/생성")
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="학습하기")
    t.add_argument("--data", required=True, help="학습할 텍스트 파일(.txt, UTF-8)")
    t.add_argument("--size", choices=PRESETS, default="medium")
    t.add_argument("--out", default="out", help="결과 저장 폴더")
    t.add_argument("--iters", type=int, default=5000, help="학습 반복 횟수")
    t.add_argument("--batch", type=int, default=64)
    t.add_argument("--accum", type=int, default=1, help="그래디언트 누적(메모리 부족할 때 batch를 줄이고 늘리기)")
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--warmup", type=int, default=100)
    t.add_argument("--dropout", type=float, default=0.1)
    t.add_argument("--block_size", type=int, default=0, help="한 번에 보는 글자 수(0이면 크기 기본값)")
    t.add_argument("--eval_every", type=int, default=250)
    t.add_argument("--eval_batches", type=int, default=20)
    t.add_argument("--device", default="auto", help="auto / cuda / mps / cpu")
    t.add_argument("--seed", type=int, default=1337)
    t.add_argument("--resume", action="store_true", help="저장된 체크포인트에서 이어서 학습")
    t.add_argument("--port", type=int, default=1000, help="학습 현황 웹 페이지 포트 (0이면 끄기)")
    t.add_argument("--minutes", type=float, default=0, help="이 시간(분) 동안만 학습 (0이면 --iters 만큼)")
    t.add_argument("--min_char_count", type=int, default=1, help="이 횟수보다 적게 나온 글자는 □로 바꾸기 (다국어일 때 20~50)")
    t.add_argument("--no_browser", action="store_true", help="브라우저 자동으로 열지 않기")
    t.set_defaults(fn=train)

    g = sub.add_parser("generate", help="학습한 모델로 글쓰기")
    g.add_argument("--out", default="out")
    g.add_argument("--prompt", default="\n")
    g.add_argument("--tokens", type=int, default=400, help="만들 글자 수")
    g.add_argument("--temperature", type=float, default=0.8, help="높을수록 엉뚱하고 창의적")
    g.add_argument("--top_k", type=int, default=40)
    g.add_argument("--device", default="auto")
    g.set_defaults(fn=generate)

    c = sub.add_parser("chat", help="터미널에서 질문하면 답하기")
    c.add_argument("--out", default="out")
    c.add_argument("--tokens", type=int, default=200, help="답의 최대 글자 수")
    c.add_argument("--temperature", type=float, default=0.5, help="낮을수록 안정적인 답")
    c.add_argument("--top_k", type=int, default=20)
    c.add_argument("--device", default="auto")
    c.set_defaults(fn=chat)

    s = sub.add_parser("serve", help="학습된 모델로 localhost 플레이그라운드 열기")
    s.add_argument("--out", default="out")
    s.add_argument("--port", type=int, default=1000)
    s.add_argument("--tokens", type=int, default=200)
    s.add_argument("--temperature", type=float, default=0.5)
    s.add_argument("--top_k", type=int, default=20)
    s.add_argument("--device", default="auto")
    s.add_argument("--no_browser", action="store_true")
    s.set_defaults(fn=serve)

    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()

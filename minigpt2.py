"""
minigpt2.py - 미니 GPT v2: GPT-2와 같은 방식으로 처음부터 직접 만드는 언어 모델
  1) 토크나이저(BPE) 직접 학습   - 글자 대신 자주 나오는 낱말 조각 단위
  2) 사전학습(pretrain)          - 한국어·영어 위키백과를 읽으며 언어와 상식 익히기
  3) 대화학습(sft)               - 질문/답 데이터로 '물으면 답하기' 배우기
학습하는 동안 http://localhost:1000 에 남은 시간, /playground 에서 바로 질문.

Colab (한 번에):
  pip install datasets tokenizers
  python -u minigpt2.py all --pretrain_minutes 150 --sft_minutes 25
내 컴퓨터:
  pip install torch tokenizers
  python minigpt2.py serve          (out2 폴더의 모델로 localhost:1000/playground)
"""
import argparse
import json
import math
import os
import random
import time
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from mini_gpt import GPT, WebApp, count_params, pick_device, wait_forever

EOT = "<|endoftext|>"
PRESETS = {
    "test":  dict(n_layer=2, n_head=2, n_embd=64, block_size=64),      # 동작 확인용
    "small": dict(n_layer=8, n_head=8, n_embd=512, block_size=512),    # 약 41M (T4 2~3시간에 알맞음)
    "gpt2":  dict(n_layer=12, n_head=12, n_embd=768, block_size=512),  # 약 110M = GPT-2 small (A100/L4용)
    "big":   dict(n_layer=20, n_head=16, n_embd=1024, block_size=512),  # 약 285M
}


def log(*x):
    print(*x, flush=True)


# ------------------------------------------------------------------ 1. 데이터 + 토크나이저
def iter_wiki(lang, mb):
    from datasets import load_dataset
    ds = load_dataset("wikimedia/wikipedia", f"20231101.{lang}", split="train", streaming=True)
    got, limit = 0, mb * 1024 * 1024
    for r in ds:
        t = r["text"].strip()
        if len(t) < 200:
            continue
        doc = r["title"] + "\n" + t
        got += len(doc.encode("utf-8"))
        yield doc
        if got >= limit:
            break


def iter_aya(max_len=1500):
    from datasets import load_dataset
    for name in ("CohereLabs/aya_dataset", "CohereForAI/aya_dataset"):
        try:
            ds = load_dataset(name, split="train")
            break
        except Exception as e:  # noqa: BLE001
            log("받기 실패:", name, e)
    else:
        return
    for r in ds:
        q, a = (r.get("inputs") or "").strip(), (r.get("targets") or "").strip()
        if q and a and len(q) + len(a) <= max_len:
            yield " ".join(q.split()), a


def rebuild_sft(a, web=None):
    """기존 토크나이저/사전학습 데이터는 두고, 대화학습 데이터만 새로 만든다 (knowledge_detail 반영)."""
    import make_qa
    tok, eot = load_tok(a.out)
    pairs, nk = make_qa.build()
    sft = list(pairs) * a.know_repeat
    log(f"상식 질문/답 {len(sft):,}쌍 (용어 {nk}개)")
    aya = list(iter_aya())
    log(f"다국어 질문/답(Aya) {len(aya):,}쌍")
    sft += aya
    random.Random(0).shuffle(sft)
    total = 0
    with open(os.path.join(a.out, "sft_x.bin"), "wb") as fx, open(os.path.join(a.out, "sft_m.bin"), "wb") as fm:
        for i in range(0, len(sft), 2000):
            b = sft[i:i + 2000]
            qs = tok.encode_batch([f"질문: {q}\n답:" for q, _ in b])
            ans = tok.encode_batch([" " + x for _, x in b])
            xs, ms = [], []
            for qe, ae in zip(qs, ans):
                xs += qe.ids + ae.ids + [eot]
                ms += [0] * len(qe.ids) + [1] * (len(ae.ids) + 1)
            np.asarray(xs, dtype=np.uint16).tofile(fx)
            np.asarray(ms, dtype=np.uint8).tofile(fm)
            total += len(xs)
    log(f"대화학습 데이터 새로 만듦 {total / 1e6:.0f}M 토큰")


def prep(a, web=None):
    os.makedirs(a.out, exist_ok=True)
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    import make_qa

    def status(msg):
        log(msg)
        if web:
            web.status.update(sample="[준비] " + msg)

    # 텍스트 모으기 → jsonl
    pre_path, sft_path = os.path.join(a.out, "pretrain.jsonl"), os.path.join(a.out, "sft.jsonl")
    if a.local_text:  # 인터넷 없이 시험할 때
        txt = open(a.local_text, encoding="utf-8").read()
        docs = [d for d in txt.split("\n\n") if d.strip()]
        with open(pre_path, "w", encoding="utf-8") as f:
            for d in docs:
                f.write(json.dumps({"t": d}, ensure_ascii=False) + "\n")
        sft = [(d.split("\n답:")[0][3:].strip(), d.split("\n답:")[1].strip()) for d in docs if "\n답:" in d]
    else:
        with open(pre_path, "w", encoding="utf-8") as f:
            for lang, mb in (("ko", a.ko_mb), ("en", a.en_mb)):
                n = 0
                for d in iter_wiki(lang, mb):
                    f.write(json.dumps({"t": d}, ensure_ascii=False) + "\n")
                    n += 1
                    if n % 20000 == 0:
                        status(f"위키백과({lang}) {n:,}개 받는 중…")
                status(f"위키백과({lang}) {n:,}개 완료")
        pairs, nk = make_qa.build()
        sft = list(pairs) * a.know_repeat
        status(f"상식 질문/답 {len(sft):,}쌍 (용어 {nk}개)")
        aya = list(iter_aya())
        status(f"다국어 질문/답(Aya) {len(aya):,}쌍")
        sft += aya
    random.Random(0).shuffle(sft)
    with open(sft_path, "w", encoding="utf-8") as f:
        for q, ans in sft:
            f.write(json.dumps({"q": q, "a": ans}, ensure_ascii=False) + "\n")

    # 토크나이저(BPE) 학습
    status(f"토크나이저 학습 중 (낱말 조각 {a.vocab:,}개)…")

    def sample_text():
        budget = a.tok_sample_mb * 1024 * 1024
        for path, key in ((pre_path, "t"), (sft_path, "a")):
            used = 0
            for line in open(path, encoding="utf-8"):
                t = json.loads(line)[key]
                used += len(t)
                yield t
                if used > budget // 2:
                    break

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=a.vocab, min_frequency=2, special_tokens=[EOT],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(sample_text(), trainer=trainer)
    tok.save(os.path.join(a.out, "tokenizer.json"))
    eot = tok.token_to_id(EOT)
    status(f"토크나이저 완료 (낱말 조각 {tok.get_vocab_size():,}개)")

    # 숫자(토큰)로 바꿔서 .bin 저장
    def batches(path, key, n=2000):
        buf = []
        for line in open(path, encoding="utf-8"):
            buf.append(json.loads(line)[key] if key else json.loads(line))
            if len(buf) == n:
                yield buf
                buf = []
        if buf:
            yield buf

    total = 0
    with open(os.path.join(a.out, "pretrain.bin"), "wb") as f:
        for b in batches(pre_path, "t"):
            ids = []
            for e in tok.encode_batch(b):
                ids += e.ids + [eot]
            np.asarray(ids, dtype=np.uint16).tofile(f)
            total += len(ids)
    status(f"사전학습 데이터 {total / 1e6:.0f}M 토큰")

    total = 0
    with open(os.path.join(a.out, "sft_x.bin"), "wb") as fx, open(os.path.join(a.out, "sft_m.bin"), "wb") as fm:
        for b in batches(sft_path, None):
            qs = tok.encode_batch([f"질문: {r['q']}\n답:" for r in b])
            ans = tok.encode_batch([" " + r["a"] for r in b])
            xs, ms = [], []
            for qe, ae in zip(qs, ans):
                xs += qe.ids + ae.ids + [eot]
                ms += [0] * len(qe.ids) + [1] * (len(ae.ids) + 1)  # 답 부분만 채점
            np.asarray(xs, dtype=np.uint16).tofile(fx)
            np.asarray(ms, dtype=np.uint8).tofile(fm)
            total += len(xs)
    status(f"대화학습 데이터 {total / 1e6:.0f}M 토큰")
    os.remove(pre_path)


# ------------------------------------------------------------------ 2. 학습 (시간 제한)
def amp_setup(device):
    if device != "cuda":
        return nullcontext(), torch.amp.GradScaler("cuda", enabled=False) if hasattr(torch, "amp") else None
    bf16 = torch.cuda.get_device_capability()[0] >= 8
    ctx = torch.autocast("cuda", dtype=torch.bfloat16 if bf16 else torch.float16)
    return ctx, torch.amp.GradScaler("cuda", enabled=not bf16)


def load_tok(out):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(out, "tokenizer.json"))
    return tok, tok.token_to_id(EOT)


@torch.no_grad()
def generate(model, tok, eot, prompt, device, max_new=500, temperature=0.6, top_k=30, rep_penalty=1.15):
    model.eval()
    ids = tok.encode(prompt).ids
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    out = []
    for _ in range(max_new):
        logits, _ = model(idx[:, -model.block_size:])
        logits = logits[0, -1].float()
        if rep_penalty != 1.0 and out:  # 같은 말 반복 줄이기
            prev = torch.tensor(sorted(set(out[-64:])), device=device)
            logits[prev] = torch.where(logits[prev] > 0, logits[prev] / rep_penalty, logits[prev] * rep_penalty)
        logits = logits / max(temperature, 1e-5)
        v, _ = torch.topk(logits, min(top_k, logits.numel()))
        logits[logits < v[-1]] = float("-inf")
        nxt = torch.multinomial(F.softmax(logits, -1), 1).item()
        if nxt == eot:
            break
        out.append(nxt)
        idx = torch.cat([idx, torch.tensor([[nxt]], device=device)], 1)
        if "\n질문:" in tok.decode(out[-8:]):
            break
    return tok.decode(out).split("\n질문:")[0].strip()


def train_stage(a, stage, model, cfg, device, web, tok, eot):
    """stage = 'pretrain' 또는 'sft'. 정해진 시간(분) 동안 학습."""
    minutes = a.pretrain_minutes if stage == "pretrain" else a.sft_minutes
    lr_max = a.lr if stage == "pretrain" else a.lr * 0.3
    if a.resume and stage == "pretrain":
        lr_max = a.lr * 0.5
    B, T = a.batch, cfg["block_size"]
    if stage == "pretrain":
        data = np.memmap(os.path.join(a.out, "pretrain.bin"), dtype=np.uint16, mode="r")
        mask = None
    else:
        data = np.memmap(os.path.join(a.out, "sft_x.bin"), dtype=np.uint16, mode="r")
        mask = np.memmap(os.path.join(a.out, "sft_m.bin"), dtype=np.uint8, mode="r")
    n_val = max(len(data) // 100, T * 4)
    split = len(data) - n_val

    def batch(val=False):
        lo, hi = (split, len(data) - T - 1) if val else (0, split - T - 1)
        ix = np.random.randint(lo, hi, B)
        x = np.stack([data[i:i + T] for i in ix]).astype(np.int64)
        y = np.stack([data[i + 1:i + 1 + T] for i in ix]).astype(np.int64)
        if mask is not None:
            m = np.stack([mask[i + 1:i + 1 + T] for i in ix])
            y[m == 0] = -1  # 질문 부분은 채점 안 함
        x, y = torch.from_numpy(x), torch.from_numpy(y)
        if device == "cuda":
            return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
        return x.to(device), y.to(device)

    ctx, scaler = amp_setup(device)
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=lr_max, betas=(0.9, 0.95), fused=(device == "cuda"))

    fwd = torch.nn.DataParallel(model) if (device == "cuda" and torch.cuda.device_count() > 1) else model
    log(f"GPU {torch.cuda.device_count() if device == 'cuda' else 0}장 사용")

    def loss_of(x, y):
        with ctx:
            logits, _ = fwd(x)
        return F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), ignore_index=-1)

    @torch.no_grad()
    def evaluate():
        model.eval()
        L = sum(loss_of(*batch(True)).item() for _ in range(a.eval_batches)) / a.eval_batches
        model.train()
        return L

    probe = "대한민국은" if stage == "pretrain" else "질문: 깃허브가 뭐야?\n답:"
    name = "사전학습" if stage == "pretrain" else "대화학습"
    ckpt_path = os.path.join(a.out, f"ckpt_{stage}.pt")
    log(f"=== {name} {minutes}분 시작 · 데이터 {len(data) / 1e6:.0f}M 토큰 · 한 번에 {B * T * a.accum:,} 토큰")
    t0, it, best, last_eval = time.time(), 0, float("inf"), 0.0
    warm = max(1, a.warmup)
    model.train()
    if web:
        web.status.update(phase="training", iter=0, total=0, eta=minutes * 60, elapsed=0.0)
    while True:
        el = time.time() - t0
        frac = el / (minutes * 60)
        if frac >= 1:
            break
        lr = lr_max * (it + 1) / warm if it < warm else lr_max * (0.1 + 0.45 * (1 + math.cos(math.pi * frac)))
        for g in opt.param_groups:
            g["lr"] = lr
        tot = 0.0
        for _ in range(a.accum):
            loss = loss_of(*batch()) / a.accum
            scaler.scale(loss).backward()
            tot += loss.item()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        it += 1
        el = time.time() - t0
        if web:
            rate = el / it
            web.status.update(iter=it, total=it + int(max(0, minutes * 60 - el) / rate), elapsed=round(el, 1),
                              eta=round(max(0, minutes * 60 - el), 1), sec_per_iter=round(rate, 3), loss=round(tot, 4))
        if el - last_eval > a.eval_seconds or it == 1:
            last_eval = el
            with web.lock if web else nullcontext():
                vl = evaluate()
                smp = generate(model, tok, eot, probe, device, max_new=60)
                model.train()
            log(f"[{name}] {it}번 · 학습 {tot:.3f} · 검증 {vl:.3f} · {el / 60:.1f}/{minutes}분 · 샘플: {smp[:80]!r}")
            if web:
                web.status.update(val=round(vl, 4), sample=f"[{name}] {probe.strip()} → {smp}")
            if vl < best:
                best = vl
                torch.save({"model": model.state_dict(), "config": cfg, "stage": stage, "val": vl, "iter": it}, ckpt_path)
    vl = evaluate()
    if vl < best:
        torch.save({"model": model.state_dict(), "config": cfg, "stage": stage, "val": vl, "iter": it}, ckpt_path)
        best = vl
    model.load_state_dict(torch.load(ckpt_path, map_location=device)["model"])
    log(f"=== {name} 끝 · {it}번 · 가장 좋은 검증 손실 {best:.3f}")
    return model


def build_model(a, vocab, device):
    size = a.size
    if size == "auto":
        size = "gpt2" if device == "cuda" and torch.cuda.get_device_capability()[0] >= 8 else "small"
    cfg = dict(PRESETS[size], vocab_size=vocab, dropout=0.0)
    model = GPT(**cfg).to(device)
    log(f"모델 {size} · 파라미터 {count_params(model) / 1e6:.1f}M · 장치 {device}"
        + (f" ({torch.cuda.get_device_name()})" if device == "cuda" else ""))
    return model, cfg


def run_all(a):
    device = pick_device(a.device)
    torch.manual_seed(1337)
    np.random.seed(1337)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    web = WebApp(a.port, False) if a.port else None
    if web:
        web.start()
    if not a.skip_prep:
        prep(a, web)
    tok, eot = load_tok(a.out)
    model, cfg = build_model(a, tok.get_vocab_size(), device)
    if a.resume:
        ck = torch.load(os.path.join(a.out, a.resume), map_location=device)
        sd = {k: v.float() for k, v in ck["model"].items()}
        old_cfg = ck.get("config")
        if old_cfg and (old_cfg["n_layer"], old_cfg["n_embd"]) != (cfg["n_layer"], cfg["n_embd"]):
            import grow_model  # 작은 체크포인트면 자동으로 키워서 이어 학습
            log(f"크기 키우기: {old_cfg['n_layer']}층/{old_cfg['n_embd']}차원 -> {cfg['n_layer']}층/{cfg['n_embd']}차원")
            sd, _ = grow_model.grow_width(sd, {k: old_cfg[k] for k in ("n_layer", "n_head", "n_embd", "block_size", "vocab_size")}, cfg["n_embd"], old_cfg["n_layer"])
            sd, _ = grow_model.grow_depth(sd, dict(old_cfg, n_embd=cfg["n_embd"], n_head=cfg["n_head"]), cfg["n_layer"])
        model.load_state_dict(sd)
        log(f"이어서 학습: {a.resume} 불러옴 (이전 검증 손실 {ck.get('val', '?')})")
    if a.rebuild_sft:
        rebuild_sft(a, web)
    if web:
        web.answer_fn = lambda q: generate(model, tok, eot, f"질문: {q}\n답:", device)
    if a.pretrain_minutes > 0:
        model = train_stage(a, "pretrain", model, cfg, device, web, tok, eot)
    if a.sft_minutes > 0:
        model = train_stage(a, "sft", model, cfg, device, web, tok, eot)
    # 내 컴퓨터용으로 가볍게 저장 (fp16)
    final = {"model": {k: v.half() for k, v in model.state_dict().items()}, "config": cfg}
    torch.save(final, os.path.join(a.out, "minigpt2.pt"))
    log("✅ 모두 끝! out2/minigpt2.pt 와 out2/tokenizer.json 을 내려받으세요.")
    for q in ("안녕하세요", "깃허브가 뭐야?", "안티그래비티가 뭐야?", "What is the capital of France?"):
        log(f"  질문: {q}\n  답: {generate(model, tok, eot, f'질문: {q}' + chr(10) + '답:', device)}")
    if web:
        model.eval()
        web.status.update(phase="done", eta=0.0)
        wait_forever(f"계속 http://localhost:{a.port}/playground 에서 질문할 수 있어요.")


def serve(a):
    device = pick_device(a.device)
    tok, eot = load_tok(a.out)
    low = bool(os.environ.get("MINIGPT_LOWMEM"))
    path = os.path.join(a.out, "minigpt2.pt")
    try:
        ck = torch.load(path, map_location="cpu", mmap=True) if low else torch.load(path, map_location=device)
    except Exception:
        ck = torch.load(path, map_location=device)
    if low:
        torch.set_default_dtype(torch.bfloat16)
    model = GPT(**ck["config"]).to(device)
    if low:
        model.load_state_dict(ck["model"])
        torch.set_default_dtype(torch.float32)
    else:
        model.load_state_dict({k: v.float() for k, v in ck["model"].items()})
    del ck
    model.eval()
    web = WebApp(a.port, not a.no_browser)
    web.answer_fn = lambda q: generate(model, tok, eot, f"질문: {q}\n답:", device, temperature=a.temperature)
    web.status.update(phase="ready")
    if web.start():
        wait_forever("서버 시작! 브라우저에서 위 주소를 열어 보세요. (끝내려면 Ctrl+C)")


def main():
    p = argparse.ArgumentParser(description="미니 GPT v2")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("all", help="데이터 준비 → 사전학습 → 대화학습")
    t.add_argument("--out", default="out2")
    t.add_argument("--size", default="auto", choices=["auto"] + list(PRESETS))
    t.add_argument("--ko_mb", type=int, default=900, help="한국어 위키백과 양(MB)")
    t.add_argument("--en_mb", type=int, default=600, help="영어 위키백과 양(MB)")
    t.add_argument("--know_repeat", type=int, default=3)
    t.add_argument("--vocab", type=int, default=32000)
    t.add_argument("--tok_sample_mb", type=int, default=300)
    t.add_argument("--local_text", default="", help="인터넷 없이 시험할 텍스트 파일")
    t.add_argument("--skip_prep", action="store_true")
    t.add_argument("--resume", default="", help="이어서 학습할 체크포인트 (예: ckpt_pretrain.pt)")
    t.add_argument("--rebuild_sft", action="store_true", help="대화학습 데이터만 새로 만들기")
    t.add_argument("--pretrain_minutes", type=float, default=150)
    t.add_argument("--sft_minutes", type=float, default=25)
    t.add_argument("--batch", type=int, default=16)
    t.add_argument("--accum", type=int, default=4)
    t.add_argument("--lr", type=float, default=6e-4)
    t.add_argument("--warmup", type=int, default=300)
    t.add_argument("--eval_seconds", type=float, default=120)
    t.add_argument("--eval_batches", type=int, default=20)
    t.add_argument("--device", default="auto")
    t.add_argument("--port", type=int, default=1000)
    t.set_defaults(fn=run_all)
    s = sub.add_parser("serve", help="학습된 v2 모델로 localhost:1000/playground")
    s.add_argument("--out", default="out2")
    s.add_argument("--port", type=int, default=1000)
    s.add_argument("--temperature", type=float, default=0.6)
    s.add_argument("--device", default="auto")
    s.add_argument("--no_browser", action="store_true")
    s.set_defaults(fn=serve)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()

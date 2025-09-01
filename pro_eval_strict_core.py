#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pro_eval_strict_core.py

원칙(절대 준수):
  1) 공식 지표: sacreBLEU BLEU-4 (corpus, lowercase, BP) / chrF++ (corpus, beta=2, char6+word2, lowercase)
  2) 문장 매칭 1:1 (헝가리안, 중복 금지)
  3) 전 문장 평가: ref의 모든 문장을 평가에 포함 (미매칭 ref는 hyp=""로 0점 반영; 드롭 없음)

정렬 유사도:
  - 기본: sentence chrF++ (0..1)
  - 옵션: sentence BLEU, 또는 둘의 혼합(--sim mix --w_bleu 0.5)
  - 순서(대각선) 편향/길이비 편향/밴드 제약으로 먼 매칭 억제 (평가에는 영향 X)

필요: pip install sacrebleu scipy numpy
"""

import argparse, re
from pathlib import Path
from typing import List, Tuple, Dict
import numpy as np
from sacrebleu.metrics import BLEU, CHRF
from scipy.optimize import linear_sum_assignment

# ---------- I/O ----------
def read_lines(p: Path) -> List[str]:
    txt = p.read_text(encoding="utf-8", errors="ignore").replace("\r\n","\n").replace("\r","\n")
    return [ln.strip() for ln in txt.split("\n") if ln.strip()!=""]

def norm(s: str) -> str:
    return re.sub(r"\s+"," ", s.strip().lower())

# ---------- scorers ----------
def build_scorers(tokenize: str):
    tok = tokenize.lower().strip()
    if tok == "spm":  # sacreBLEU에서 spm은 flores101로 대체
        tok = "flores101"
    b_sent = BLEU(lowercase=True, effective_order=True, tokenize=tok)  # sentence BLEU (0..100)
    b_corp = BLEU(lowercase=True, effective_order=True, tokenize=tok)  # corpus BLEU
    c_sent = CHRF(beta=2.0, char_order=6, word_order=2, lowercase=True)  # chrF++ sentence/corpus
    c_corp = CHRF(beta=2.0, char_order=6, word_order=2, lowercase=True)
    # tokenizer 함수(디버그/토큰 길이)
    tok_fn = None
    for attr in ("tokenizer", "_tokenizer"):
        if hasattr(b_corp, attr):
            tok_fn = getattr(b_corp, attr)
            break
    return tok, b_sent, b_corp, c_sent, c_corp, tok_fn

def bleu_sentence01(b_sent: BLEU, hyp: str, ref: str) -> float:
    return b_sent.sentence_score(hyp, [ref]).score / 100.0

def chrf_sentence01(c_sent: CHRF, hyp: str, ref: str) -> float:
    return c_sent.sentence_score(hyp, [ref]).score / 100.0

# ---------- similarity (for alignment only) ----------
def build_sim_matrix(
    refs: List[str], hyps: List[str],
    b_sent: BLEU, c_sent: CHRF,
    sim_mode: str = "chrf", w_bleu: float = 0.5,
    diag_bias: float = 0.3, len_bias: float = 0.3, band: int = 0
) -> np.ndarray:
    """
    sim_mode: chrf | bleu | mix (mix는 w_bleu * BLEU + (1-w_bleu) * chrF++)
    편향: 순서(대각선), 길이비(문자 길이), 밴드(|j - round(i*M/N)| > band 큰 페널티)
    """
    N, M = len(refs), len(hyps)
    S_bleu = np.zeros((N,M), dtype=float)
    S_chrf = np.zeros((N,M), dtype=float)

    for i, r in enumerate(refs):
        for j, h in enumerate(hyps):
            if sim_mode in ("bleu", "mix"):
                S_bleu[i,j] = bleu_sentence01(b_sent, h, r)   # 0..1
            if sim_mode in ("chrf", "mix"):
                S_chrf[i,j] = chrf_sentence01(c_sent, h, r)   # 0..1

    if sim_mode == "bleu":
        S = S_bleu
    elif sim_mode == "chrf":
        S = S_chrf
    else:
        w = max(0.0, min(1.0, w_bleu))
        S = w*S_bleu + (1.0-w)*S_chrf

    # diagonal bias
    if diag_bias > 0.0 and N > 1 and M > 1:
        vi = np.arange(N)/(N-1); vj = np.arange(M)/(M-1)
        for i in range(N):
            for j in range(M):
                S[i,j] -= diag_bias * (abs(vi[i]-vj[j])**2)

    # length-ratio bias (char length)
    if len_bias > 0.0:
        rl = [len(norm(r)) for r in refs]
        hl = [len(norm(h)) for h in hyps]
        for i in range(N):
            for j in range(M):
                lr = hl[j] / max(1, rl[i])
                S[i,j] -= len_bias * abs(lr - 1.0)

    # band constraint
    if band and band > 0 and N>0 and M>0:
        big = 1e6
        for i in range(N):
            j0 = int(round(i * (M / max(1.0, N))))
            lo, hi = max(0, j0 - band), min(M-1, j0 + band)
            if lo > 0:
                S[i, :lo] -= big
            if hi < M-1:
                S[i, hi+1:] -= big

    return S

# ---------- Hungarian 1:1 ----------
def hungarian_align(S: np.ndarray) -> List[Tuple[int,int]]:
    C = -S
    ri, cj = linear_sum_assignment(C)
    return list(zip(ri.tolist(), cj.tolist()))  # len = min(N,M)

# ---------- metrics ----------
def bleu_corpus(b_corp: BLEU, hyps: List[str], refs: List[str]) -> float:
    return b_corp.corpus_score(hyps, [refs]).score  # %

def chrf_corpus(c_corp: CHRF, hyps: List[str], refs: List[str]) -> float:
    return c_corp.corpus_score(hyps, [refs]).score  # %

# ---------- main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, type=Path)
    ap.add_argument("--hyp", required=True, type=Path)
    ap.add_argument("--tokenize", default="intl", help="13a|intl|flores101|spm|none (spm→flores101)")
    ap.add_argument("--sim", choices=["chrf","bleu","mix"], default="chrf", help="alignment similarity")
    ap.add_argument("--w_bleu", type=float, default=0.5, help="when --sim mix, weight for BLEU (0..1)")
    ap.add_argument("--diag_bias", type=float, default=0.3)
    ap.add_argument("--len_bias",  type=float, default=0.3)
    ap.add_argument("--band", type=int, default=0, help="|j - round(i*M/N)| > band → heavy penalty")
    ap.add_argument("--macro_chrf", action="store_true")
    ap.add_argument("--print_pairs", action="store_true")
    args = ap.parse_args()

    refs = read_lines(args.ref)
    hyps = read_lines(args.hyp)
    tok, b_sent, b_corp, c_sent, c_corp, tok_fn = build_scorers(args.tokenize)

    # 1) alignment (unique 1:1)
    S = build_sim_matrix(refs, hyps, b_sent, c_sent,
                         sim_mode=args.sim, w_bleu=args.w_bleu,
                         diag_bias=args.diag_bias, len_bias=args.len_bias, band=args.band)
    pairs = hungarian_align(S)  # 중복 금지

    # 2) evaluate all refs: unmatched refs → empty hyp (penalty), drop 없음
    matched = {i: j for (i, j) in pairs}
    ref_used, hyp_used = [], []
    for i in range(len(refs)):
        if i in matched:
            ref_used.append(refs[i]); hyp_used.append(hyps[matched[i]])
        else:
            ref_used.append(refs[i]); hyp_used.append("")

    # 3) official corpus metrics
    bleu = bleu_corpus(b_corp, hyp_used, ref_used)
    chrf = chrf_corpus(c_corp, hyp_used, ref_used)

    print(f"[INFO] refs={len(refs)}, hyps={len(hyps)}, matched={len(pairs)} (unique 1:1, no drop)")
    print(f"Corpus BLEU-4 ({tok}) : {bleu:.2f}")
    print(f"Corpus chrF++         : {chrf:.2f}")

    # 4) BLEU internals (BP, lengths, p1..p4)
    res = b_corp.corpus_score(hyp_used, [ref_used])
    print(f"[BLEU parts] BP={res.bp:.3f}  len={res.sys_len}/{res.ref_len}  p={res.precisions}")

    # 5) (옵션) 문장별 chrF++ 평균
    if args.macro_chrf:
        vals = []
        for (i, j) in pairs:
            vals.append(c_sent.sentence_score(hyps[j], [refs[i]]).score)
        macro = sum(vals)/len(vals) if vals else 0.0
        print(f"Macro chrF++ (avg of sentence scores): {macro:.2f}")

    # 6) (옵션) 상위 50쌍 출력
    if args.print_pairs:
        flat = [(S[i,j], i, j) for (i,j) in pairs]
        flat.sort(reverse=True)
        print("\n# Top-50 aligned pairs by similarity (sim, ref_idx, hyp_idx):")
        for s,i,j in flat[:50]:
            print(f"{s:6.3f}  ({i:4d}, {j:4d})")

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
translate_txt_pipeline.py

- 한 파일로 Whisper 추출본/교정본 TXT를 각각 MarianMT, M2M100으로 번역
- GPU 있으면 자동 사용(+ 혼합정밀), 없으면 CPU
- 배치 번역 + beam search + 길이/반복 패널티로 품질 안정화
- 한국어↔영어 기본, 다른 언어쌍도 --src/--tgt로 지정

필요:
  pip install torch transformers sentencepiece

예시:
  python translate_txt_pipeline.py --src_txt data/whisper.src.txt --corr_txt data/whisper.corrected.txt --src ko --tgt en --out_dir outputs_txt
"""

import os, sys, json, time, argparse, math, re
from pathlib import Path
from typing import List, Optional, Dict, Tuple

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# ----------------------------- 유틸 -----------------------------
def read_lines(p: Path) -> List[str]:
    with open(p, "r", encoding="utf-8") as f:
        lines = [ln.rstrip("\n\r") for ln in f]
    # 기본 전처리: 공백 정리 + 비가시문자 제거(과도하지 않게)
    cleaned = []
    for s in lines:
        s = re.sub(r"\s+", " ", s).strip()
        s = s.replace("\u200b", "")  # zero-width space
        cleaned.append(s)
    return cleaned

def write_lines(p: Path, lines: List[str]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for ln in lines:
            f.write(ln + "\n")

def chunked(lst: List[str], n: int):
    for i in range(0, len(lst), n):
        yield lst[i:i+n]

def pick_device(device_arg: Optional[str]) -> torch.device:
    if device_arg and device_arg.lower() in ("cpu", "cuda"):
        if device_arg.lower() == "cuda" and not torch.cuda.is_available():
            print("[WARN] --device=cuda 지정했지만 CUDA 사용 불가. CPU로 전환.")
            return torch.device("cpu")
        return torch.device(device_arg.lower())
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def suggests_for_marian(src: str, tgt: str) -> str:
    # 언어쌍별 권장 MarianMT 모델 매핑 (필수쌍 위주, 부족하면 m2m100에 맡김)
    table = {
        ("ko","en"): "Helsinki-NLP/opus-mt-ko-en",
        ("en","ko"): "Helsinki-NLP/opus-mt-en-ko",
        ("ja","en"): "Helsinki-NLP/opus-mt-ja-en",
        ("en","ja"): "Helsinki-NLP/opus-mt-en-jap",
        ("en","vi"): "Helsinki-NLP/opus-mt-en-vi",
        ("vi","en"): "Helsinki-NLP/opus-mt-vi-en",
        ("en","zh"): "Helsinki-NLP/opus-mt-en-zh",
        ("zh","en"): "Helsinki-NLP/opus-mt-zh-en",
    }
    return table.get((src, tgt), "Helsinki-NLP/opus-mt-{}-{}".format(src, tgt))

def suggests_for_m2m() -> str:
    return "facebook/m2m100_418M"

def get_m2m_lang_code(lang: str) -> str:
    """
    M2M100 언어코드는 ISO와 대체로 비슷하나,
    중국어는 'zh' 대신 'zh'/'zh_CN'/'zh_TW' 등 사용 가능.
    기본값을 심플하게 맵핑.
    """
    lang = lang.lower()
    m = {
        "ko":"ko",
        "en":"en",
        "ja":"ja",
        "zh":"zh",      # 필요시 zh_CN/zh_TW로 조정
        "vi":"vi",
        "th":"th",
        "fil":"tl",     # Filipino → tl
        "tl":"tl",
    }
    return m.get(lang, lang)

# -------------------------- 번역 엔진 ---------------------------
class Seq2SeqTranslator:
    def __init__(self, model_id, device, m2m_src_lang=None, m2m_tgt_lang=None, fp16=True):
        self.model_id = model_id
        self.device = device
        self.fp16 = fp16 and (device.type == "cuda")

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_id)
        self.model.to(device)

        self.is_m2m = "m2m100" in model_id.lower()
        self.m2m_src_lang = m2m_src_lang
        self.m2m_tgt_lang = m2m_tgt_lang
        if self.is_m2m:
            assert self.m2m_src_lang is not None, "M2M100 사용 시 m2m_src_lang 필요"
            assert self.m2m_tgt_lang is not None, "M2M100 사용 시 m2m_tgt_lang 필요"
            self.tokenizer.src_lang = self.m2m_src_lang  # ← 반드시 지정
            
    @torch.no_grad()
    def translate_batch(
        self,
        lines: List[str],
        max_new_tokens: int = 160,
        num_beams: int = 4,
        length_penalty: float = 1.05,
        repetition_penalty: float = 1.1,
        no_repeat_ngram_size: int = 3,
        pad_trunc: int = 1024,
    ) -> List[str]:
        if not lines:
            return []

        enc = self.tokenizer(
            lines,
            padding=True,
            truncation=True,
            max_length=pad_trunc,
            return_tensors="pt",
        )
        enc = {k: v.to(self.device) for k, v in enc.items()}

        gen_kwargs = dict(
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            length_penalty=length_penalty,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
        )

        if self.is_m2m:
            forced_id = self.tokenizer.get_lang_id(self.m2m_tgt_lang)
            gen_kwargs["forced_bos_token_id"] = forced_id

        if self.fp16:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                out = self.model.generate(**enc, **gen_kwargs)
        else:
            out = self.model.generate(**enc, **gen_kwargs)

        texts = self.tokenizer.batch_decode(out, skip_special_tokens=True)
        # 후처리(과도하지 않게): 공백 정리
        texts = [re.sub(r"\s+", " ", t).strip() for t in texts]
        return texts

    def translate_lines(
        self,
        lines: List[str],
        batch_size: int = 16,
        **gen_kwargs
    ) -> List[str]:
        result = []
        for batch in chunked(lines, batch_size):
            result.extend(self.translate_batch(batch, **gen_kwargs))
        return result

# --------------------------- 메인 로직 ---------------------------
def run_once(
    variant_name: str,          # "whisper" or "corrected"
    lines: List[str],
    out_dir: Path,
    marian_id: str,
    m2m_id: str,
    src_lang: str,
    tgt_lang: str,
    device: torch.device,
    batch_size: int,
    gen_params: Dict,
    use_fp16: bool,
) -> Dict:
    stats: Dict[str, Dict] = {}

    # MarianMT
    t0 = time.time()
    marian = Seq2SeqTranslator(model_id=marian_id, device=device, fp16=use_fp16)
    m_out = marian.translate_lines(lines, batch_size=batch_size, **gen_params)
    t1 = time.time()
    mar_out_path = out_dir / "marianmt" / f"{variant_name}.txt"
    write_lines(mar_out_path, m_out)
    stats["marianmt"] = {
        "model_id": marian_id,
        "lines": len(lines),
        "elapsed_sec": round(t1 - t0, 3),
        "throughput_line_per_sec": round(len(lines) / (t1 - t0 + 1e-9), 3),
    }

    # M2M100
    t0 = time.time()
    src_code = get_m2m_lang_code(src_lang)
    tgt_code = get_m2m_lang_code(tgt_lang)
    m2m = Seq2SeqTranslator(model_id=m2m_id, device=device, m2m_src_lang=src_code, m2m_tgt_lang=tgt_code, fp16=use_fp16)
    m2m_out = m2m.translate_lines(lines, batch_size=batch_size, **gen_params)
    t1 = time.time()
    m2m_out_path = out_dir / "m2m100" / f"{variant_name}.txt"
    write_lines(m2m_out_path, m2m_out)
    stats["m2m100"] = {
        "model_id": m2m_id,
        "lines": len(lines),
        "elapsed_sec": round(t1 - t0, 3),
        "throughput_line_per_sec": round(len(lines) / (t1 - t0 + 1e-9), 3),
    }

    return stats

def main():
    ap = argparse.ArgumentParser(description="TXT → MarianMT / M2M100 번역 파이프라인 (Whisper 원문/교정본)")
    ap.add_argument("--src_txt", required=True, help="Whisper 추출 txt 경로")
    ap.add_argument("--corr_txt", default=None, help="Whisper 교정본 txt 경로 (옵션)")
    ap.add_argument("--src", default="ko", help="소스 언어 코드 (기본 ko)")
    ap.add_argument("--tgt", default="en", help="타깃 언어 코드 (기본 en)")
    ap.add_argument("--out_dir", default="outputs_txt", help="출력 디렉토리 루트")
    ap.add_argument("--device", default=None, help="cpu | cuda (기본: 자동)")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_new_tokens", type=int, default=160)
    ap.add_argument("--num_beams", type=int, default=4)
    ap.add_argument("--length_penalty", type=float, default=1.05)
    ap.add_argument("--repetition_penalty", type=float, default=1.1)
    ap.add_argument("--no_repeat_ngram_size", type=int, default=3)
    ap.add_argument("--pad_trunc", type=int, default=1024)
    ap.add_argument("--fp16", action="store_true", help="CUDA에서 혼합정밀 사용(속도↑, 메모리↓)")
    ap.add_argument("--marian_id", default=None, help="MarianMT 모델 ID 직접 지정(옵션)")
    ap.add_argument("--m2m_id", default=None, help="M2M100 모델 ID 직접 지정(옵션)")
    args = ap.parse_args()

    device = pick_device(args.device)
    use_fp16 = bool(args.fp16 and device.type == "cuda")

    src_lang = args.src.lower()
    tgt_lang = args.tgt.lower()

    marian_id = args.marian_id or suggests_for_marian(src_lang, tgt_lang)
    m2m_id = args.m2m_id or suggests_for_m2m()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    gen_params = dict(
        max_new_tokens=args.max_new_tokens,
        num_beams=args.num_beams,
        length_penalty=args.length_penalty,
        repetition_penalty=args.repetition_penalty,
        no_repeat_ngram_size=args.no_repeat_ngram_size,
        pad_trunc=args.pad_trunc,
    )

    summary: Dict[str, Dict] = {
        "config": {
            "device": str(device),
            "fp16": use_fp16,
            "src": src_lang,
            "tgt": tgt_lang,
            "batch_size": args.batch_size,
            "gen_params": gen_params,
            "marian_id": marian_id,
            "m2m_id": m2m_id,
        },
        "runs": {}
    }

    # --- Whisper 원문 ---
    src_path = Path(args.src_txt)
    if not src_path.exists():
        print(f"[ERR] src_txt 없음: {src_path}", file=sys.stderr)
        sys.exit(2)
    lines_src = read_lines(src_path)
    print(f"[INFO] Whisper 원문 {len(lines_src)}줄")

    stats_whisper = run_once(
        variant_name="whisper",
        lines=lines_src,
        out_dir=out_dir,
        marian_id=marian_id,
        m2m_id=m2m_id,
        src_lang=src_lang,
        tgt_lang=tgt_lang,
        device=device,
        batch_size=args.batch_size,
        gen_params=gen_params,
        use_fp16=use_fp16,
    )
    summary["runs"]["whisper"] = stats_whisper

    # --- Whisper 교정본(옵션) ---
    if args.corr_txt:
        corr_path = Path(args.corr_txt)
        if not corr_path.exists():
            print(f"[WARN] corr_txt 경로가 존재하지 않음: {corr_path} (건너뜀)")
        else:
            lines_corr = read_lines(corr_path)
            print(f"[INFO] Whisper 교정본 {len(lines_corr)}줄")
            stats_corr = run_once(
                variant_name="corrected",
                lines=lines_corr,
                out_dir=out_dir,
                marian_id=marian_id,
                m2m_id=m2m_id,
                src_lang=src_lang,
                tgt_lang=tgt_lang,
                device=device,
                batch_size=args.batch_size,
                gen_params=gen_params,
                use_fp16=use_fp16,
            )
            summary["runs"]["corrected"] = stats_corr

    # 요약 저장
    sum_path = out_dir / "summary.json"
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n== Summary ==")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\n[OK] 결과 저장: {out_dir}")

if __name__ == "__main__":
    main()

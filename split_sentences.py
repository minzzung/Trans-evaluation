#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import re, argparse
from pathlib import Path

def split_text(text: str, lang: str):
    # 공통: CRLF 통일 + 공백 정리
    t = text.replace("\r\n", "\n").replace("\r", "\n")
    t = re.sub(r"[ \t]+", " ", t).strip()

    # 문장 구분자: ., !, ?, …, 그리고 전각 문장부호 포함
    # 구분자 뒤 공백(또는 줄끝)을 기준으로 분할. 구분자는 보존.
    # 약어(e.g., etc.) 예외 처리는 단순화를 위해 생략.
    SENT_SPLIT = r"(?<=[\.!?…。！？])\s+"

    sents = re.split(SENT_SPLIT, t)
    # 문장 끝 구두점이 유실되지 않도록 한번 더 보정(마지막 조각 등)
    cleaned = []
    for s in sents:
        s = s.strip()
        if not s:
            continue
        # 줄중간 개행 제거(있다면)
        s = re.sub(r"\s*\n\s*", " ", s)
        cleaned.append(s)
    return cleaned

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp", help="입력 txt")
    ap.add_argument("-o", "--out", required=True, help="출력 txt (문장당 한 줄)")
    ap.add_argument("--lang", default="ko", choices=["ko","en"], help="언어 힌트(지금은 공통 규칙)")
    args = ap.parse_args()

    p_in  = Path(args.inp)
    p_out = Path(args.out)
    txt = p_in.read_text(encoding="utf-8", errors="ignore")
    sents = split_text(txt, args.lang)
    p_out.parent.mkdir(parents=True, exist_ok=True)
    p_out.write_text("\n".join(sents), encoding="utf-8")
    print(f"[ok] wrote {len(sents)} lines -> {p_out}")

if __name__ == "__main__":
    main()

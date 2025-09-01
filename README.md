# =====================
# README.md
# =====================


"""
# TransEval (MT)


세 가지 번역 모델(m2m100, mBART-50, MarianMT)을 동일한 데이터셋으로 번역·평가하는 프로젝트입니다.


- 모델:
- `facebook/m2m100_418M`
- `facebook/mbart-large-50-many-to-many-mmt`
- `Helsinki-NLP/opus-mt-<SRC>-<TGT>` (예: ko-en)
- 지표: BLEU, chrF, (선택) COMET
- 성능: 처리 시간, 평균 지연(latency), 처리량(throughput), (선택) GPU 메모리 피크


## 1) 설치
```bash
python -m venv .venv && source .venv/bin/activate # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```


> **오프라인 환경**: `scripts/download_models.py`로 미리 모델 가중치를 받아 캐시에 저장한 후, `HF_HUB_OFFLINE=1` 환경변수를 설정해 사용합니다.


## 2) 데이터 준비
`data/ko-en/` 밑에 아래 두 파일을 준비하세요.
- `test.src.txt` : 한 줄당 한 문장 (소스언어, 예: 한국어)
- `test.ref.txt` : 동일 라인의 참조 번역 (타깃언어, 예: 영어)


## 3) 번역 실행 예시 (ko→en)
```bash
# m2m100
python scripts/translate.py \
--model m2m100 \
--src ko --tgt en \
--src_file data/ko-en/test.src.txt \
--out outputs/m2m100/preds.txt


# mBART-50
python scripts/translate.py \
--model mbart50 \
--src ko --tgt en \
--src_file data/ko-en/test.src.txt \
--out outputs/mbart50/preds.txt


# MarianMT
python scripts/translate.py \


python scripts/translate_txt.py --model m2m100 --src ko --tgt en --src_file data/ko-en/test.txt --out outputs/m2m100/preds.txt --batch_size 16 --max_new_tokens 128 --num_beams 4 --device auto
python scripts/translate_txt.py --model marianmt --src ko --tgt en --src_file data/ko-en/test.txt --out outputs/marianmt/preds.txt --batch_size 16 --max_new_tokens 128 --num_beams 4 --device auto
python scripts/evaluate_txt.py --ref data/ko-en/test.ref.txt --hyp outputs/m2m100/preds.txt --lowercase --strip_punct --save_json outputs/m2m100/metrics_txt.json
python scripts/evaluate_txt.py --ref data/ko-en/test.ref.txt --hyp outputs/marianmt/preds.txt --lowercase --strip_punct --save_json outputs/marianmt/metrics_txt.json


#####최종-번역 및 저장
python translate_txt_pipeline.py `
  --src_txt "data\whisper.src.txt" `
  --corr_txt "data\whisper.corrected.txt" `
  --src ko --tgt en `
  --out_dir outputs_cpu `
  --device cpu


python translate_txt_pipeline.py `
  --src_txt "whisper.src.txt" `
  --corr_txt "whisper.corrected.txt" `
  --src ko --tgt en `
  --out_dir outputs_gpu `
  --device cuda --fp16


####최종 - 결과비교
python .\pro_eval_strict_core.py `
  --ref gold.ref.txt `
  --hyp "outputs_cpu\m2m100\whisper.txt" `
  --tokenize intl --sim chrf --macro_chrf --print_pairs

python .\pro_eval_strict_core.py `
  --ref gold.ref.txt `
  --hyp "outputs_cpu\m2m100\corrected.txt" `
  --tokenize intl --sim chrf --macro_chrf --print_pairs

python .\pro_eval_strict_core.py `
  --ref gold.ref.txt `
  --hyp "outputs_cpu\marianmt\whisper.txt" `
  --tokenize intl --sim chrf --macro_chrf --print_pairs

python .\pro_eval_strict_core.py `
  --ref gold.ref.txt `
  --hyp "outputs_cpu\marianmt\corrected.txt" `
  --tokenize intl --sim chrf --macro_chrf --print_pairs

#조금 널널
#위스퍼추출 + MarianMT
python .\pro_eval_strict_core.py --ref "gold.ref.txt" --hyp "outputs_cpu\marianmt\whisper.txt" --tokenize intl --sim mix --w_bleu 0.4 --diag_bias 0.1 --len_bias 0.2 --band 12 --macro_chrf | Tee-Object -FilePath "outputs_cpu\eval_whisper_marianmt.txt"

#위스퍼추출 + M2M100
python .\pro_eval_strict_core.py --ref "gold.ref.txt" --hyp "outputs_cpu\m2m100\whisper.txt" --tokenize intl --sim mix --w_bleu 0.4 --diag_bias 0.1 --len_bias 0.2 --band 12 --macro_chrf | Tee-Object -FilePath "outputs_cpu\eval_whisper_m2m100.txt"

#위스퍼교정 + MarianMT
python .\pro_eval_strict_core.py --ref "gold.ref.txt" --hyp "outputs_cpu\marianmt\corrected.txt" --tokenize intl --sim mix --w_bleu 0.4 --diag_bias 0.1 --len_bias 0.2 --band 12 --macro_chrf | Tee-Object -FilePath "outputs_cpu\eval_corrected_marianmt.txt"

#위스퍼교정 + M2M100
python .\pro_eval_strict_core.py --ref "gold.ref.txt" --hyp "outputs_cpu\m2m100\corrected.txt" --tokenize intl --sim mix --w_bleu 0.4 --diag_bias 0.1 --len_bias 0.2 --band 12 --macro_chrf | Tee-Object -FilePath "outputs_cpu\eval_corrected_m2m100.txt"

=====한번에
# 정답 파일
$REF = "gold.ref.txt"

# 공통 옵션(배열로 토큰 분리!)
$Args = @(
  "--tokenize","intl",
  "--sim","mix","--w_bleu","0.4",
  "--diag_bias","0.1","--len_bias","0.2",
  "--band","12",
  "--macro_chrf"
)

# 케이스 4종
$CASES = @(
  @{ title = "위스퍼추출 + M2M100";  hyp = "outputs_cpu\m2m100\whisper.txt";    out = "outputs_cpu\eval_whisper_m2m100.txt" },
  @{ title = "위스퍼교정 + M2M100";  hyp = "outputs_cpu\m2m100\corrected.txt";  out = "outputs_cpu\eval_corrected_m2m100.txt" },
  @{ title = "위스퍼추출 + Marian";  hyp = "outputs_cpu\marianmt\whisper.txt";  out = "outputs_cpu\eval_whisper_marianmt.txt" },
  @{ title = "위스퍼교정 + Marian";  hyp = "outputs_cpu\marianmt\corrected.txt";out = "outputs_cpu\eval_corrected_marianmt.txt" }
)

foreach ($c in $CASES) {
  Write-Host "`n=== $($c.title) ===" -ForegroundColor Cyan
  python .\pro_eval_strict_core.py --ref $REF --hyp $($c.hyp) @Args | Tee-Object -FilePath $($c.out)
}

=====
##유연하게
# 위스퍼교정 + MarianMT (정렬 유연화 프리셋)
python .\pro_eval_strict_core.py `
  --ref "gold.ref.txt" `
  --hyp "outputs_cpu\marianmt\corrected.txt" `
  --tokenize flores101 `
  --sim mix --w_bleu 0.6 `
  --diag_bias 0.0 --len_bias 0.1 --band 20 `
  --macro_chrf `
  | Tee-Object -FilePath "outputs_cpu\eval_corrected_marianmt_loose.txt"

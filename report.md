# TinyASR against tajweed-v2 (1 January 2027)

The question: can Telegram's TinyASR Arabic encoder, or another small open Quran encoder, make Rattil's tajweed and decision models better?

**No. Keep `tajweed-v2-int7.onnx` and `decide-int7.onnx`.** On held-out speakers of surah al-Ikhlas, TinyASR does not hear real missing bounces or missing vowels better than the listening model already in the app. A decide head on TinyASR features finds planted letter and vowel changes, because those heads learn the four verses; it does not find the mistakes people actually made.

Nothing in `public/model/` was changed.

## What Rattil uses today

- Listening model: `public/model/tajweed-v2-int7.onnx`, 23.7 MB. Input is 80-band log-mel, 10 ms frames, 0.4 s of silence on each side. Output every 20 ms: 43 log-probabilities and a 192-number inner vector.
- Decision model: `public/model/decide-int7.onnx`, 2.8 MB. For each expected sound it sees nine moments of that inner vector and the mean between neighbours, and names which of 43 sounds was said, or none. It is never told the text.
- Alignment: CTC through those 43 scores (`research/scripts/decide/align.c`).
- Evaluation convention: a sound is doubted when the score crosses the threshold that doubts 0.5 % of correctly said sounds.

## What exists to build on

Inspected on Hugging Face, not from memory:

| | TinyASR Arabic | Quran-tiny | Rattil tajweed-v2 |
|---|---|---|---|
| Where | [TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) | [Abdou/quran-asr-tiny](https://huggingface.co/Abdou/quran-asr-tiny) | this repository |
| Licence on the card | Apache 2.0 | MIT | Apache 2.0 weights |
| What it writes | Arabic letters, 12 dialect packs | Quran letters, no vowels | 43 Quran sounds, with vowels and the bounce |
| Architecture | Zipformer, causal, chunk 32, left context 128 | Conformer CTC, 16 M numbers | already in the app |
| Encoder output | 40 ms, 512 numbers | 40 ms, 320 numbers | 20 ms, 192 numbers |
| Disk | 244 MB float32 checkpoint; 31.3 MB INT4 runtime | 65.8 MB float32 ONNX; 18.9 MB int8 | 23.7 MB |
| Arabic float32 file | `model.dequantized.safetensors` (expanded from INT4, not the original master) | `model.pt` | int7 ONNX |

TinyASR's training tree (`train/run.py`, `train/zipformer_v9a/`) is written for CUDA, k2 and icefall. The encoder was loaded here on CPU with the published Zipformer code and a small stand-in for k2's Swoosh kernels. Full-context encoding was forced; the shipped Arabic runtime uses chunk 32.

Quran-tiny is the other practical tiny Quran encoder found. It writes letters only, so it was used as a second frozen backbone, not as a tajweed model.

## Data and split

[azizbekphd/ikhlas_recitations](https://huggingface.co/datasets/azizbekphd/ikhlas_recitations) (MIT): 1,503 rows, 1,497 distinct recordings, 384 speakers, four verses of al-Ikhlas, every sound marked. Six metadata rows are duplicates of the same file; one of those pairs disagrees, and the first row was kept.

Speakers were split with seed 7: 192 train, 192 test, 741 and 756 recordings. No speaker is on both sides. PCA of TinyASR and Quran-tiny frames was fit on training speakers only. Alignment of every recording used tajweed-v2 scores, so the decide heads are compared on the same places.

Planted mistakes: on test recordings marked correct (`T`), one consonant or one short vowel of the text was changed, and the doubt of that written sound was scored. Real mistakes: missing bounce (`ݚ` against `ۮ`), the vowel left out in *kufuwan*, and the other vowel in verse 3, as in `research/scripts/decide/real.py`.

## Head-to-head, held-out speakers

Planted recall and false alarms at the 0.5 % threshold. Real mistakes: recall at 0.5 % and 5 % of kept sounds doubted, and AUC (0.5 = guessing).

| | Planted letter | Planted vowel | False alarm, letters | Missing bounce, 0.5 % / 5 % | Bounce AUC | *kufuwan* vowel, 0.5 % / 5 % | Vowel AUC |
|---|---|---|---|---|---|---|---|
| tajweed-v2 CTC alone | 95.8 % | 93.6 % | 0.50 % | 4.0 % / 31.0 % | **0.901** | 8.0 % / 48.0 % | **0.879** |
| shipped tajweed-v2 + decide-int7 | 99.0 % | 98.1 % | 0.50 % | 2.9 % / 20.6 % | 0.725 | 0.0 % / 17.3 % | 0.868 |
| tajweed-v2 features, fresh decide head | 100 % | 100 % | 0.50 % | 0.6 % / 3.8 % | 0.456 | 0.0 % / 12.0 % | 0.639 |
| TinyASR frozen + decide head | 99.7 % | 99.7 % | 0.50 % | 3.0 % / 9.1 % | 0.497 | 1.3 % / 8.0 % | 0.545 |
| TinyASR last stack adapted, 18 min CPU | 99.7 % | 99.4 % | 0.50 % | 2.5 % / 10.3 % | 0.509 | 0.0 % / 8.0 % | 0.564 |
| Quran-tiny frozen + decide head | 99.7 % | 99.0 % | 0.50 % | 0.0 % / 6.1 % | 0.520 | 0.0 % / 5.3 % | 0.446 |
| tajweed-v2 + TinyASR, fused | 100 % | 100 % | 0.50 % | 1.3 % / 10.3 % | 0.584 | 0.0 % / 18.7 % | 0.721 |

Counts on the test speakers: 311 planted letters, 311 planted vowels, 525 missing bounces against 423 kept bounces, 75 missing *kufuwan* vowels against 111 kept.

tajweed-v2 CTC, at the aligned phone frames of the test speakers: 86.1 % of 14,908 sounds match the expected phone. That figure is agreement with the text, not with what the person said.

The fresh decide heads reach 98–100 % planted recall because al-Ikhlas has four short verses and the heads were trained on those verses. The same heads then write the expected bounce even when the recording is marked without it: bounce AUC falls to about 0.5. The shipped decide head, trained on many hours and many surahs, keeps bounce AUC 0.725. The listening model alone is still the best bounce detector here (AUC 0.901, 31 % of missing bounces at 5 % false doubts).

Fusion does not beat tajweed-v2. TinyASR features do not carry a complementary bounce signal that the decide head can use.

Adaptation of TinyASR's last encoder stack ran 6,334 steps, 18.0 minutes on this CPU. Training loss fell from 7.7 to about 0.53 (CTC toward the expected Ikhlas sounds, plus distillation from tajweed-v2). The adapted features did not improve real-mistake AUC over the frozen encoder (0.509 against 0.497).

## Size, memory, latency

Measured on this machine, CPU, one thread for ONNX and the PyTorch encoders, 16 Ikhlas clips. Chunk times are the median time to hear a 160 ms or 320 ms piece as a fresh utterance, not a persistent streaming state.

| | Disk | RSS after load, fresh process | Full-utterance RTF | 160 ms chunk | 320 ms chunk |
|---|---|---|---|---|---|
| tajweed-v2 int7 | 23.7 MB | +269 MB | 0.023 | 9.6 ms | 10.9 ms |
| decide-int7 | 2.8 MB | small | 0.45 ms for 8 sounds | | |
| TinyASR Arabic float32 encoder | 244 MB checkpoint | +480 MB | 0.049 | 31.5 ms | 35.9 ms |
| TinyASR Arabic INT4 runtime | 31.3 MB | not run here | | | |
| Quran-tiny float32 | 65.8 MB ONNX | +310 MB | 0.007 | 6.0 ms | 7.2 ms |
| Quran-tiny int8 | 18.9 MB | not run here | | | |

TinyASR is slower than tajweed-v2 on this CPU and larger once the float32 encoder is loaded. The INT4 pack is 31 MB, still larger than tajweed-v2, and it writes letters, not the 43 tajweed sounds. Quran-tiny is faster, and its int8 file is smaller, but its frozen features do not hear the real tajweed mistakes.

## What worked, what did not

- The shipped pair still wins the measurement that matters: real missing bounce and the *kufuwan* vowel, on speakers the new heads did not hear.
- TinyASR Arabic can be run and fine-tuned on CPU. After a short adaptation it still does not separate missing bounces (AUC 0.51).
- A decide head on any of these features can be taught to reject a planted wrong letter in al-Ikhlas. That is not evidence that the backbone hears tajweed.
- Putting TinyASR beside tajweed-v2 did not raise real-mistake recall.

## If a GPU fine-tune is done later

Do not replace tajweed-v2 with TinyASR on the strength of this run. The useful next training is the one `research/models.md` already points to: keep tajweed-v2, and teach the decision model with many recordings in which people marked what was really said, across many surahs. A GPU run of TinyASR would only be worth it if the target were letter transcription, not the 43-sound tajweed decision. If that is tried, start from the Arabic INT4 pack or its dequantized checkpoint, keep a speaker-held-out test, and score real marked mistakes, not planted ones alone.

## How to repeat it

Scripts: `scripts/`. They expect the recordings and checkpoints under `$TINYASR_WORK` (default `/home/ubuntu/tinyasr-work`), and the Rattil models and helpers from [ahmadshah2103/rattil](https://github.com/ahmadshah2103/rattil) at commit `7cc88d3aa9d86cec0a960e172e82ba1bdbe061da`. Raw numbers: `results/results.json`, `metrics.csv`, `systems.json`.

```bash
node --experimental-strip-types scripts/prepare_phones.ts "$TINYASR_WORK/ikh_phones.json"
python scripts/extract.py
python scripts/experiment.py
python scripts/remeasure.py
```

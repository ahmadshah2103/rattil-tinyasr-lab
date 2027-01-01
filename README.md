# Rattil TinyASR vs tajweed-v2

Held-out speaker experiment: can Telegram's TinyASR Arabic encoder, or Abdou's Quran-tiny encoder, beat Rattil's shipped tajweed listener on real mistakes in surah al-Ikhlas?

**Verdict: keep `tajweed-v2-int7.onnx` and `decide-int7.onnx`.** TinyASR hears missing bounces and missing vowels worse than the listening model already in the app. A decide head on TinyASR features finds planted letter and vowel changes, because those heads learn the four verses; the same heads miss the mistakes people actually made.

Source: [ahmadshah2103/rattil](https://github.com/ahmadshah2103/rattil) branch `cursor/tinyasr-tajweed-experiment-190d`, commit `7cc88d3aa9d86cec0a960e172e82ba1bdbe061da`. Full write-up: [report.md](report.md). Raw numbers: [results/](results/). Scripts: [scripts/](scripts/).

## Setup

Rattil today:

- Listening model: `tajweed-v2-int7.onnx`, 23.7 MB. 80-band log-mel, 10 ms frames, 0.4 s of silence on each side. Output every 20 ms: 43 log-probabilities and a 192-number inner vector.
- Decision model: `decide-int7.onnx`, 2.8 MB. For each expected sound it sees nine moments of that inner vector and the mean between neighbours, and names which of 43 sounds was said, or none. It is never told the text.
- Alignment: CTC through those 43 scores.
- Evaluation: a sound is doubted when the score crosses the threshold that doubts 0.5 % of correctly said sounds.

Compared systems:

| | TinyASR Arabic | Quran-tiny | Rattil tajweed-v2 |
|---|---|---|---|
| Where | [TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) | [Abdou/quran-asr-tiny](https://huggingface.co/Abdou/quran-asr-tiny) | Rattil |
| Licence | Apache 2.0 | MIT | Apache 2.0 weights |
| Writes | Arabic letters | Quran letters, no vowels | 43 Quran sounds, with vowels and the bounce |
| Architecture | Zipformer, causal | Conformer CTC, 16 M numbers | already in the app |
| Encoder output | 40 ms, 512 numbers | 40 ms, 320 numbers | 20 ms, 192 numbers |

TinyASR was loaded on CPU with the published Zipformer code and a small stand-in for k2's Swoosh kernels. Full-context encoding was forced. Quran-tiny was used as a second frozen backbone for features.

Each candidate encoder fed a decide-style head trained on the same Ikhlas training speakers. Fusion concatenates tajweed-v2 inner vectors with TinyASR features. TinyASR's last encoder stack was also adapted for 6,334 steps (18.0 minutes on CPU) with CTC toward the expected Ikhlas sounds plus distillation from tajweed-v2.

## Data and split

[azizbekphd/ikhlas_recitations](https://huggingface.co/datasets/azizbekphd/ikhlas_recitations) (MIT): 1,503 metadata rows, **1,497 distinct recordings**, **384 speakers**, four verses of al-Ikhlas, every sound marked. Six rows are duplicate files; one pair disagrees, and the first row was kept.

Speakers were split with seed 7: **192 train / 192 test**, 741 and 756 recordings. No speaker is on both sides. PCA of TinyASR and Quran-tiny frames was fit on training speakers only. Alignment of every recording used tajweed-v2 scores, so the decide heads are compared on the same places.

Planted mistakes: on test recordings marked correct, one consonant or one short vowel of the text was changed. Real mistakes: missing bounce, the vowel left out in *kufuwan*, and the other vowel in verse 3.

Test counts: 311 planted letters, 311 planted vowels, 525 missing bounces against 423 kept bounces, 75 missing *kufuwan* vowels against 111 kept.

## Head-to-head, held-out speakers

Planted recall and false alarms at the 0.5 % threshold. Real mistakes: recall at 0.5 % and 5 % of kept sounds doubted, and AUC (0.5 = guessing).

| | Planted letter | Planted vowel | False alarm, letters | Missing bounce, 0.5 % / 5 % | Bounce AUC | *kufuwan* vowel, 0.5 % / 5 % | Vowel AUC |
|---|---|---|---|---|---|---|---|
| tajweed-v2 CTC | 95.8 % | 93.6 % | 0.50 % | 4.0 % / 31.0 % | **0.901** | 8.0 % / 48.0 % | **0.879** |
| shipped + decide-int7 | 99.0 % | 98.1 % | 0.50 % | 2.9 % / 20.6 % | 0.725 | 0.0 % / 17.3 % | 0.868 |
| TinyASR frozen | 99.7 % | 99.7 % | 0.50 % | 3.0 % / 9.1 % | 0.497 | 1.3 % / 8.0 % | 0.545 |
| TinyASR adapted | 99.7 % | 99.4 % | 0.50 % | 2.5 % / 10.3 % | 0.509 | 0.0 % / 8.0 % | 0.564 |
| Abdou/quran-asr-tiny | 99.7 % | 99.0 % | 0.50 % | 0.0 % / 6.1 % | 0.520 | 0.0 % / 5.3 % | 0.446 |
| fusion | 100 % | 100 % | 0.50 % | 1.3 % / 10.3 % | 0.584 | 0.0 % / 18.7 % | 0.721 |

The fresh decide heads reach 98–100 % planted recall because al-Ikhlas has four short verses and the heads were trained on those verses. The same heads then write the expected bounce even when the recording is marked without it: bounce AUC falls to about 0.5. The shipped decide head, trained on many hours and many surahs, keeps bounce AUC 0.725. The listening model alone is still the best bounce detector here (AUC 0.901, 31 % of missing bounces at 5 % false doubts).

Fusion stays behind tajweed-v2. Adapted TinyASR features left real-mistake AUC at 0.509, next to 0.497 for the frozen encoder.

## Systems

Measured on CPU, one thread for ONNX and the PyTorch encoders, 16 Ikhlas clips. Chunk times are the median time to hear a 160 ms piece as a fresh utterance.

| | Disk | RSS after load | Full-utterance RTF | 160 ms chunk |
|---|---|---|---|---|
| tajweed-v2 int7 | 23.7 MB | +269 MB | 0.023 | 9.6 ms |
| decide-int7 | 2.8 MB | small | 0.45 ms for 8 sounds | |
| TinyASR Arabic float32 encoder | 244 MB checkpoint | +480 MB | 0.049 | 31.5 ms |
| TinyASR Arabic INT4 runtime | 31.3 MB | not run | | |
| Quran-tiny float32 | 65.8 MB ONNX | +310 MB | 0.007 | 6.0 ms |
| Quran-tiny int8 | 18.9 MB | not run | | |

TinyASR is slower than tajweed-v2 on this CPU and larger once the float32 encoder is loaded. The INT4 pack is 31 MB, still larger than tajweed-v2, and it writes letters. Quran-tiny is faster, and its int8 file is smaller; its frozen features still miss the real tajweed mistakes.

## Layout

- [report.md](report.md) — full experiment note
- [scripts/](scripts/) — extraction, heads, adaptation, and remeasure
- [results/metrics.csv](results/metrics.csv), [results/results.json](results/results.json), [results/systems.json](results/systems.json)

A full rerun needs the recordings and checkpoints under `$TINYASR_WORK`, plus the Rattil tree at the source commit for the shipped ONNX models, CTC aligner, and phonetizer. See [scripts/README.md](scripts/README.md).

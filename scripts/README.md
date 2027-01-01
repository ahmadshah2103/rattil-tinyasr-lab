# TinyASR against tajweed-v2

These scripts made the numbers in [../report.md](../report.md). Recordings and checkpoints stay outside the repository.

They were copied from [ahmadshah2103/rattil](https://github.com/ahmadshah2103/rattil) branch `cursor/tinyasr-tajweed-experiment-190d` at commit `7cc88d3aa9d86cec0a960e172e82ba1bdbe061da`. A full rerun still needs that Rattil tree for `public/model/tajweed-v2-int7.onnx`, `public/model/decide-int7.onnx`, `research/scripts/decide/align.c`, and the phonetizer used by `prepare_phones.ts`.

```bash
export TINYASR_WORK=/home/ubuntu/tinyasr-work
# Python 3.12 with torch CPU, onnxruntime, numpy, scipy, soundfile, safetensors,
# kaldi-native-fbank, huggingface_hub, soxr
node --experimental-strip-types scripts/prepare_phones.ts "$TINYASR_WORK/ikh_phones.json"
python scripts/extract.py
python scripts/experiment.py
python scripts/remeasure.py
```

The speaker split is by reciter id, seed 7. Training speakers never appear in the test numbers.

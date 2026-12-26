# two-beat-models

Speech model files for [Two Beat](https://github.com/m0tive/two-beat), kept apart so that they stay out of the game's history. GitHub Pages serves them at `https://m0tive.github.io/two-beat-models/`.

**Experimental.** Used only by a test page that checks roughly whether a player said their line. See [the notes](https://github.com/m0tive/two-beat/blob/main/notes/word-matching.md).

## `sanoasr-2m-v1/`

[sanoASR 2M](https://huggingface.co/ampixa/sanoasr) by Ampixa Labs: a small English speech recogniser.

| File                | What it is                                 |
| ------------------- | ------------------------------------------ |
| `encoder.int8.onnx` | Encoder, whole utterance at once           |
| `decoder.int8.onnx` | Prediction network, last two tokens        |
| `joiner.int8.onnx`  | Joiner, scores for 500 tokens              |
| `tokens.txt`        | The tokens, as published                   |
| `SHA256SUMS`        | Checksums; the game checks what it fetches |

**Changed from the original:** converted from the published PyTorch checkpoint to ONNX, with the matrix multiplication weights stored as 8-bit integers. `tokens.txt` is unchanged.

Input: 80-bin log-mel features at 100 frames a second from 16 kHz audio (kaldi style, no dither, `snip_edges` off, top frequency 7600 Hz).

A published folder never changes. A different file gets a new folder (`-v2`).

## Making the files again

Python 3.13:

```sh
pip install -r convert/requirements.txt
git clone https://github.com/k2-fsa/icefall && git -C icefall checkout f3353b772b0f8f4c7b0c74dc091ebbb0f2d417bf
curl -LO https://huggingface.co/ampixa/sanoasr/resolve/main/sanoasr-2m/pytorch/pretrained-epoch-30-avg-10.pt
python convert/convert.py --icefall icefall --checkpoint pretrained-epoch-30-avg-10.pt --out out
```

The script checks the checkpoint and prints checksums to compare with `SHA256SUMS`. Another machine or other package versions may give files that differ in detail.

## Licences and credit

- Model: Apache-2.0, Ampixa Labs ([licence](sanoasr-2m-v1/LICENSE)). Trained on [LibriSpeech](https://www.openslr.org/12) (Panayotov et al., 2015), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- `convert/`: Apache-2.0 ([licence](convert/LICENSE)). It uses, and in two places adapts, model code from [icefall](https://github.com/k2-fsa/icefall) (Apache-2.0).

No voice recordings are stored here.

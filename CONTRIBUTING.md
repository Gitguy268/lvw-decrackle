# Contributing

Thanks for helping with lvw-decrackle.

By taking part you agree to the [Code of Conduct](CODE_OF_CONDUCT.md). Report security problems privately: see [SECURITY.md](SECURITY.md).

## Bad results

Open an [issue](https://github.com/Gitguy268/lvw-decrackle/issues/new/choose) that says what the source was (vinyl, shellac, tape, a clean digital file), its sample rate, and what went wrong: clicks left in, dull or pumping sound, clean music changed. Don't attach music you don't have the rights to share.

## Making a change

1. Fork the repository and create a branch from `main`.
2. Set up the data and train with the stages in `run.sh` (see "Train it" in the README).
3. If you change `model.py`, change `worklet/src/decrackle.template.js` the same way. `bash run.sh export` fails if ONNX and PyTorch disagree, and `node worklet/test/parity.mjs` fails if the worklet does.
4. Don't change the frozen real test set (`data/real_test.sha256`) or the click and hiss measures in `dsp.py` to make a number go up.
5. Open a pull request with the template filled in.

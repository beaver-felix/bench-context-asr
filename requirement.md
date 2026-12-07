Self-hosted streaming & CopyNE ASR benchmark on AISHELL (`test-ne.json` / `test_addne.json`), referencing CopyNE's NE-related metric definitions (`compute-wer.py`, `build_file_for_ne_cer.py`):

| model | NE-CER \| NE-WER | U-CER \| U-WER | NE-S \| U-S | NE-D \| U-D | NE-I \| U-I | NE-N \| U-N | NE-Recall | Delay (ms) | Processing time (s) | RTF | .asr dir |
| ----- | --------------- | ------------- | ---------- | ---------- | ---------- | ---------- | --------- | ----- | --------------- | --- | ------------------ |
| CopyNE (pre-trained w/o hotword) |
| CopyNE (pre-trained w/ hotword) |
| Zipformer-online-transducer (online pre-trained) |
| Paraformer-online-transducer (online pre-trained) |

Stride ablation (`--suite ablation`): `160ms`, `500ms`, `2000ms`, `full` across CopyNE (`w/o` & `w/` hotword), Zipformer-online-transducer, and Paraformer-online-transducer.

**the codes you created will be executed on kaggle instead of this local machine.**

uses different uv env to avoid dependency clashing for each model.

for dataset, in kaggle's code block I run this
```
!python scripts/change_wav_path.py data_to_upload/aishell_dataset/train_addne.json /kaggle/input/datasets/dullahn/aishell-libri/datasets/aishell
!python scripts/change_wav_path.py data_to_upload/aishell_dataset/dev_addne.json /kaggle/input/datasets/dullahn/aishell-libri/datasets/aishell
!python scripts/change_wav_path.py data_to_upload/aishell_dataset/test_addne.json /kaggle/input/datasets/dullahn/aishell-libri/datasets/aishell
!python scripts/change_wav_path.py data_to_upload/aishell_dataset/dev-ne.json /kaggle/input/datasets/dullahn/aishell-libri/datasets/aishell
!python scripts/change_wav_path.py data_to_upload/aishell_dataset/test-ne.json /kaggle/input/datasets/dullahn/aishell-libri/datasets/aishell
```
but on local, you can change `/kaggle/input/datasets/dullahn/aishell-libri/datasets/aishell` --> `/home/felix/steam/datasets/aishell` for testing

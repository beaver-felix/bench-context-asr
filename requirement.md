I'm not completely persuaded by this paper: https://arxiv.org/html/2305.12839

I have a list of models that might or might not support Contextual for ASR or might or might support streaming ASR in models.txt:

Please help me measure all the metrics like the example table below, you can reference https://github.com/zsLin177/CopyNE for details NE-related implementation:

| model | NE-CER \| NE-WER | U-CER \| U-WER | NE-S \| U-S | NE-D \| U-D | NE-I \| U-I | NE-N \| U-N | NE-Recall | Delay (ms) | Processing time (s) | RTF | .asr dir |
| ----- | --------------- | ------------- | ---------- | ---------- | ---------- | ---------- | --------- | ----- | --------------- | --- | ------------------ |
| CopyNE (pre-trained w/o hotword) |
| CopyNE (pre-trained w/ hotword) |
| Qwen3-ASR-1.7B (pre-trained w/o hotword) |
| Qwen3-ASR-1.7B (pre-trained w/ hotword) |
| Zipformer-online-transducer (offline pre-trained) |
| Zipformer-online-transducer (online pre-trained) |
| Paraformer-online-transducer (offline pre-trained) |
| Paraformer-online-transducer (online pre-trained) |
| Voxtral-Mini-4B-Realtime (offline pre-trained) |
| Voxtral-Mini-4B-Realtime (online pre-trained) |
| Doubao-ASR (w/o hotword) | ?
| Doubao-ASR (w/ hotword) | ?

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
but on local, you can change /kaggle/input/datasets/dullahn/aishell-libri/datasets/aishell --> /home/felix/steam/datasets/aishell for testing

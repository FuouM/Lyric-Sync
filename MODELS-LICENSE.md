# Model licenses

The code in this repository is Apache-2.0 ([LICENSE](LICENSE)). The model files (`*.onnx`, release assets listed in [models.json](models.json)) and the bundled dictionaries keep the licenses of their sources:

| File | Source | License |
|---|---|---|
| `packages/beatsync/models/beat_this.onnx`, `mel_fb_513x128.bin` | [Beat This!](https://github.com/CPJKU/beat_this) (Institute of Computational Perception, JKU Linz) | MIT |
| `packages/lyricsync/models/rmvpe/` | [RMVPE](https://github.com/Dream-High/RMVPE) | Apache-2.0 |
| `packages/lyricsync/models/harmof0/` | [HarmoF0](https://github.com/WX-Wei/HarmoF0) (Weixing Wei) | MIT |
| `packages/lyricsync/models/swift-f0/` | [Swift-F0](https://github.com/lars76/swift-f0) (Lars Nieradzik) | MIT |
| `packages/lyricsync/models/hubert-base/encoder.onnx` (also feeds `hubert-combined/` and `boundary/`) | the encoder of [Whisper tiny](https://huggingface.co/openai/whisper-tiny) (OpenAI, Apache-2.0), unchanged but stored in 8 and 16 bits, and this project's connector after it, trained to give the outputs of the HuBERT encoder of the next row on the vocals of the [MUSDB18](https://zenodo.org/records/1117372) training songs (non-commercial) and the Japanese recordings of [GTSinger](https://github.com/AaronZ345/GTSinger) (CC BY-NC-SA 4.0) | **CC BY-NC-SA 4.0** |
| `packages/lyricsync/models/hubert-base/` (the other files) | [HubertFA](https://github.com/wolfgitpr/HubertFA) multilingual singing model (wolfgitpr), on [chinese-hubert-base](https://huggingface.co/TencentGameMate/chinese-hubert-base) (MIT) | Apache-2.0 |
| `packages/lyricsync/models/hubert-combined/` | [Silasimo/HubertFA-combined](https://huggingface.co/Silasimo/HubertFA-combined) (Silas Antonisen, Iván López-Espejo), trained on GTSinger and SynthGT | **CC BY-NC-SA 4.0** |
| `packages/lyricsync/models/boundary/` | this project's syllable-boundary model: a head on `hubert-base/encoder.onnx`, trained on [GTSinger](https://github.com/AaronZ345/GTSinger) (CC BY-NC-SA 4.0) and the "Namine Ritsu" singing database by Canon. Its teacher was the previous version, which has an [mHuBERT-147](https://huggingface.co/utter-project/mHuBERT-147) backbone (CC BY-NC-SA 4.0) and also labelled the vocals of the [MUSDB18](https://zenodo.org/records/1117372) training songs (non-commercial) for it | **CC BY-NC-SA 4.0**, plus the Namine Ritsu terms below |
| `packages/lyricsync/models/lyrics-draft/` (optional: the wizard's "Draft from vocal") | [TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) (Telegram), the English part of its `en-es-it-pt` pack, converted to ONNX and stored in 8 and 16 bits | Apache-2.0 |
| `packages/lyricsync/models/lyrics-draft-ja/` (optional: the same for Japanese) | [TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) (Telegram), its `ja` pack, converted to ONNX and stored in 8 and 16 bits | Apache-2.0 |
| `packages/lyricsync/models/mecari/` (optional: the wizard's "Convert from Japanese text") | [Mecari](https://github.com/google/mecari) (Google): its WebAssembly build, built unmodified from source by this repository's CI, and its `mecari_prons` model from Mecari's release | Apache-2.0 ([copy](packages/lyricsync/models/mecari/LICENSE)) |
| `packages/lyricsync/models/transkun/` (optional: `lyricsync transcribe`, piano) | [Transkun](https://github.com/Yujia-Yan/Transkun) 2.0 (Yujia Yan, Zhiyao Duan), its released weights exported to ONNX | MIT ([copy](packages/lyricsync/models/transkun/LICENSE)) |
| `packages/lyricsync/models/tsumugi-bass/` (optional: `lyricsync transcribe`, bass) | [tsumugi](https://github.com/anime-song/tsumugi) `bass_v2` (anime-song), [weights](https://huggingface.co/anime-song/instrument_agnostic_amt) exported to ONNX | MIT ([copy](packages/lyricsync/models/tsumugi-bass/LICENSE)) |
| `packages/lyricsync/models/adtof/` (optional: `lyricsync transcribe`, drums) | [ADTOF](https://github.com/MZehren/ADTOF) (Mickaël Zehren, Marco Alunno, Paolo Bientinesi), its released weights as converted by [ADTOF-pytorch](https://github.com/xavriley/ADTOF-pytorch), exported to ONNX | **CC BY-NC-SA 4.0** |
| `packages/lyricsync/models/lv-chordia/` (optional: `lyricsync transcribe --only chords`) | [lv-chordia](https://github.com/openmirlab/lv-chordia) 1.1.0, the five networks of [ISMIR2019-Large-Vocabulary-Chord-Recognition](https://github.com/music-x-lab/ISMIR2019-Large-Vocabulary-Chord-Recognition) (Music X Lab) in one ONNX file | MIT ([copy](packages/lyricsync/models/lv-chordia/LICENSE)) |
| `ds_cmudict-07b.txt`, `japanese_dict_full.txt` (in `hubert-*`) | HubertFA's dictionaries; the English one is derived from the CMU Pronouncing Dictionary (BSD-style) | as their sources |

**Non-commercial models.** `hubert-base/encoder.onnx`, `boundary/` and `hubert-combined/` are CC BY-NC-SA 4.0: no commercial use, credit the sources, and models derived from them carry the same license. `prepare` runs all three for every song, whatever the solve method, so lyricsync as distributed with these models is for non-commercial use. `adtof/` has the same license, and only the drums of `transcribe` use it: `--drum-method bands` reads them without a model. beatsync uses only MIT-licensed files.

## Credits

- Mecari: Copyright Google LLC, licensed under the Apache License 2.0. It has no NOTICE file; the release assets are its unmodified build output and model.
- Transkun: Yujia Yan and Zhiyao Duan, "Scoring Time Intervals using Non-Hierarchical Transformer for Automatic Piano Transcription", ISMIR 2024.
- ADTOF: M. Zehren, M. Alunno and P. Bientinesi, "High-Quality and Reproducible Automatic Drum Transcription from Crowdsourced Data", Signals 2023, 4, 768-787.
- lv-chordia: J. Jiang, K. Chen, W. Li and G. Xia, "Large-Vocabulary Chord Transcription via Chord Structure Decomposition", ISMIR 2019.
- Whisper: A. Radford, J. W. Kim, T. Xu, G. Brockman, C. McLeavey and I. Sutskever, "Robust Speech Recognition via Large-Scale Weak Supervision", 2022. Weights from OpenAI's `openai/whisper-tiny` on Hugging Face (Apache-2.0).
- GTSinger: Yu Zhang et al., "GTSinger: A Global Multi-Technique Singing Corpus with Realistic Music Scores for All Singing Tasks", NeurIPS 2024 Datasets and Benchmarks.
- HubertFA-combined: please cite Silas Antonisen and Iván López-Espejo, "Synthesizing Ground Truth Phoneme Boundaries with SynthGT: A Synthetically Generated Solo-Singing Corpus" (see the model card).
- mHuBERT-147 (the teacher's backbone): utter-project (NAVER LABS Europe, Horizon Europe UTTER project).
- MUSDB18: Z. Rafii, A. Liutkus, F.-R. Stöter, S. I. Mimilakis and R. Bittner, "The MUSDB18 corpus for music separation", 2017.
- **"Namine Ritsu" singing database by Canon** (「波音リツ」歌声データベース, https://canon-voice.com/). The boundary model was trained on it.

### Namine Ritsu terms, Article 7(3)

The terms of use of the Namine Ritsu singing database require this string in the readme of a model made with it:

```
　　　＿＿＿
　 .//⌒＿＿＿　＼　　+　　　　。　　　　　+　　　　。　　　　　＊　 　　　。
　//_／　　　 ＼＼　＼ 　　　　+　　　　。　　　　　+　　　　。　　　　　＊　 　　　。
　　　　　 　　　　＼＼　＼
　　＊　 　　　+　　(（　　 |　　　 イヤッッホォォォオオォオウ！
　　　　　　　　　　　|　　∩
　　　+　　　　。　　|　　|　|　＊　 　　　+　　　　。　　　　　+　　　。　+
　　　　　　　　　　　|　　|　|
　　　　　　　　　　　|　 /　| 　 ._　　 +　　　　。　　　　　+　　　　+　　　　　＊
　　　　　 ＼￣￣~/　　　/~￣ .＼
　　　　　　||＼　　~^~^~^~　 　　　 ＼　　　　+　　　　。　　　　　+　　　　+　　　　　＊
　　　　　　||＼||￣￣￣￣￣￣￣||￣　　　　　　　　　　　　　　それがＶＩＰクオリティ
　　　　　　||　 ||￣￣￣￣￣￣￣||　　　　　　　　　　　　　https://hebi.5ch.net/news4vip/
```

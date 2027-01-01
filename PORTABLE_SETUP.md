# Installation and portability
- Python 3.12/3.13 x64; local FFmpeg and ffprobe with libass/libx264. Use PATH or local bin/; binaries are not bundled.
- NVIDIA Windows: run setup_windows.ps1 from checkout. CPU: install torch and torchaudio 2.8.0 from the matching [official PyTorch CPU index](https://pytorch.org/get-started/previous-versions/), then pip install -r requirements.txt. TorchAudio 2.9 removes the forced_align API used here.
- The script only downloads optional custom model weights when -DownloadModels and an explicitly authorized -HfRepo are provided. Check the repository license and provenance first. It may install other dependencies and tools.
- Original baseline via [TorchAudio MMS_FA](https://docs.pytorch.org/audio/2.8/generated/torchaudio.pipelines.MMS_FA.html); Whisper/stable-ts and Demucs use their own separately licensed weights. Models not included. A model cache may need multiple GB.
- Copy source only between systems. Do not share .env, cookies, account state, private logs, output, caches, or datasets. Start with .env.example. Keep links/keys in your private configuration.
- To smoke-test without model weights, use the example in README. For existing local authorized models, select the path via --aligner-ckpt or baseline. Run --help for parameters.

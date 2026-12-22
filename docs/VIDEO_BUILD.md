# Explainer Video Build & Neural-Voiceover Upgrade

The interactive project page ships two data-driven 1080p 30fps MP4 assets generated from verified repository numbers (`docs/data/falsifyvc_explorer.json`):

- `docs/assets/falsifyvc_overview.mp4` — full narrated explainer video with synchronized English voiceover and `docs/assets/falsifyvc_overview.vtt` captions.
- `docs/assets/falsifyvc_teaser.mp4` — 12-second silent looping Hero teaser illustrating the K562 linear-baseline verdict flip (`30/30 Supported` vs `A2` → `0/30 Refuted` vs `A1`).
- `docs/assets/falsifyvc_poster.png` — 1080p poster frame.

Source script (in the research workspace): `3Nature_Extension/video_builder/build_falsifyvc_video.py`.

To upgrade the narration from macOS `say -v Daniel` to a MiniMax neural voice using the installed `mmx` CLI, synthesize the 5 scene `.wav` files with `mmx speech` (same `NARRATIONS` text), replace the `say` step inside `synth_voiceover()`, and re-run `python3 build_falsifyvc_video.py`.

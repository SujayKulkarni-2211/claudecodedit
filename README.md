# ClaudeCodedIt

*Claude Code edit, or Claude coded it. Both are true.*

Code and paper for **"Edit the Score, Not the Pixels"**: how an LLM agent built its own video editor and cut a snow-park trip into beat-synced reels.

**An LLM agent built a complete video editor from scratch and used it to turn a raw camera roll of 540 photos and videos into publishable, beat-synced reels.** No video-editing app, template or editing plug-in was used. The agent wrote 1,958 lines of core analysis, planning and rendering code on general-purpose libraries, revised it through 11 versions from plain-language feedback, and delivered six reels **128 minutes after its first code upload**.

📄 **Paper:** [`paper/Edit_the_Score_paper.pdf`](paper/Edit_the_Score_paper.pdf) (IEEE format, 9 pages; LaTeX source in [`paper/latex`](paper/latex))

---

## The idea in 30 seconds

- **Built from scratch.** The agent wrote every part of the editor itself:
  - face clustering to find who is who, with no labels
  - near-duplicate detection
  - a beat-indexed planner
  - clip retiming
  - a frame-by-frame renderer

  It used only NumPy/OpenCV, dlib, librosa and ffmpeg. The build is reconstructed from the agent's own file timestamps.
- **Edit the score, not the pixels.** A 2-minute reel is **22.7 GB** of raw frames. The whole edit is a **3,670-byte plan** ("this photo, on this beat, for this many beats"), about 6 million times smaller. The agent edits the plan, and a renderer performs it like sheet music.
- **Sync guaranteed by construction.** Every cut sits on a half beat, and video can only change on its next frame. So the picture lands **0–33 ms after the beat**, with the sound always first. Viewers only notice sound-before-picture at about **45 ms** (ITU-R BT.1359), so the sync is imperceptible at any frame rate above **22.2 fps**. The proof is one line: `0 ≤ ⌈f·t⌉/f − t < 1/f`.

To our knowledge, this is the first account combining an agent-built editor, a provable perceptual sync bound, and its verification on the delivered file.

## What we measured on the published reel

| | Gaalipata (timed song) | Ilahi (control: same frames, not re-timed) |
|---|---|---|
| Cuts in the predicted 0–33 ms window | **89.3%** | 16.8% |
| Cuts within one frame of a half beat | **89.9%** | 28.9% |
| Expected by chance | 26.1% | 28.7% |
| Binomial p | **1.0 × 10⁻⁶⁰** | 0.51 |

- The cuts were detected in the actual published MP4: 149 of them, and 131 of the 132 scheduled hard cuts were found within one frame.
- The tracked beat grid sits on the song's strongest onsets: the peak is **+0.5 ms** from the grid, at 5.0× the average.
- The tempo is **117.4 bpm**, a 511 ms beat, inside the 500–600 ms range listeners prefer.
- **74.3%** of cuts land on whole beats, against 50% if they were spread evenly. Strong metrical positions are favoured (χ² p = 5.8 × 10⁻⁸), matching what music cognition predicts.
- The score is reproducible: re-running the analysis and planner gives the same reel layout, clip positions and item counts as the original render log.
- **People (secondary finding):**
  - Face clustering plus an exposure term (`Σ 1/(1 + shots so far)`) evened out shots for the two most-photographed people: **55 each**, even though one is in 39% more photos.
  - Weighted by face size and layout, attention still differs **1.56×**. Equal seats are not equal attention.
  - The exposure term has the form of Thiele's sequential proportional approval voting, which explains the limit: such rules count seats, not their size.

## How it works

```
camera roll (zip) ─► analyze.py ─► sheets.py ─► planner (render.py) ─► score ─► renderer ─► reel.mp4
                     timestamps,     people,        writes the edit          performs it
                     faces, pHash,   duplicates,    in beats                 frame by frame
                     motion          chapters,                               against B(κ)
                                     labelled contact sheets
```

- **Analysis:**
  - capture times from EXIF and file metadata
  - HOG face detection and 128-D dlib face embeddings
  - 64-bit DCT perceptual hashes
  - video windows scored by sharpness and motion
- **Understanding:**
  - Chinese Whispers face clustering, which finds 7 recurring people with no labels
  - near-duplicate detection (pHash ≤ 8 within 10 minutes)
  - chapters
  - **labelled contact sheets**, so the agent can "see" 540 files in a few images and pick shots by ID
- **The score:** a list of events `(type, start beat, length in beats, params)`. A beat map `B(κ)` turns beat indices into seconds. This is the first four events of the published reel:
  ```json
  {"type": "intro",  "start": 0,  "len": 8, "t0": 0.557, "t1": 4.76}
  {"type": "single", "start": 8,  "len": 4, "items": ["i0297"], "trans": "flash"}
  {"type": "burst",  "start": 12, "len": 2, "items": ["i0260", "i0261", "i0000", "i0002"]}
  {"type": "single", "start": 14, "len": 1, "items": ["i0005"], "trans": "cut"}
  ```
- **Clip retiming:** a clip of length `S` at speed `s` gets `ℓ = max(2, ½·round(2S/(sT)))` beats. The slot moves by at most `T/4`, and its boundaries never leave the lattice.
- **Renderer:** OpenCV and NumPy compositing, with these effects:
  - Ken Burns moves on faces
  - half-beat bursts and grids
  - a white-pop flash
  - a mip-mapped zoom-out mosaic of 382 items
  - a coin finale: a square photo morphs into a disc via an animated signed-distance shape, flips faster and faster, and lands on the logo

  Raw frames are piped to ffmpeg.
- **Variant tree:** the body is rendered once, and three finales (bold captions, faint captions, none) are joined by stream copy. With two soundtracks, that gives six reels.

## Built by an agent

The core editor (1,958 lines in `analyze.py`, `sheets.py` and `render.py`) was written, run and revised by **Claude** (Anthropic) from natural-language direction. The build history is reconstructed from file timestamps: the first draft reel came 38 minutes after the first code upload, and the six published reels after 128 minutes. Each piece of feedback became an edit of the score or a small code feature. Two examples:
- "Put the DJ dance right before the SADHU MODE flash" became a `lead_clip` on the flash event.
- "Fast-forward the slides" became clips at 3× and 4×, retimed onto the lattice.

The code ran in Google Colab next to the media in Drive. The agent drove the notebook through the browser and read results from compact printouts and frame strips. Drive and the browser were the only general connections it used; no editing service was involved.

## Watch the reels and get the data

Everything is attached to the **[v1.0 release](https://github.com/SujayKulkarni-2211/claudecodedit/releases/tag/v1.0)**:

| File | What it is |
|---|---|
| `GoodWinSun_galipata_{bold,faint,clean}_WITH_SONG.mp4` | The reel timed to Gaalipata, with three finale styles |
| `GoodWinSun_ilahi_{bold,faint,clean}.mp4` | The same frames with Ilahi and then wind. This is the paper's control: the cuts were never re-timed to this song. |
| `GoodWinSun_trip_raw.zip.part0`, `.part1` | **The full raw camera roll: 471 photos and 69 videos** from the GoodWinSun outing to the snow park and the illusion museum (8 Oct 2026). It is the exact input to the pipeline. GPS and location metadata were removed and nothing else was changed. |

Rebuild the zip after downloading both parts:

```bash
cat GoodWinSun_trip_raw.zip.part0 GoodWinSun_trip_raw.zip.part1 > GoodWinSun_trip_raw.zip   # Windows: copy /b GoodWinSun_trip_raw.zip.part0+GoodWinSun_trip_raw.zip.part1 GoodWinSun_trip_raw.zip
```

The data is released so anyone can rerun the pipeline, check every number in the paper, or try their own editing agent on the same messy, real-world camera roll. If you build something with it, open an issue and tell us.

## Repository layout

| Path | What it is |
|---|---|
| `pipeline/analyze.py` | Stage 1: ingest the zip and analyse every photo and video |
| `pipeline/sheets.py` | Stage 2: people, duplicates, chapters, labelled contact sheets |
| `pipeline/render.py` | Stage 3: beat map, planner (writes the score), renderer (performs it) |
| `pipeline/dump_score.py` | Export the executed score with beat-map times |
| `pipeline/measure_reel.py` | Measurements used in the paper (cut detection, beat alignment, dataset stats); also contains exploratory selection-rule code not used in the paper |
| `pipeline/build_notebook.py` | Builds the Colab notebook |
| `notebook/GoodWinSun_Montage.ipynb` | The actual Colab notebook the agent ran, including the last cell that published the release |
| `plans/` | The three published plans (bold, faint and clean finales) |
| `scripts/` | Render the body once plus three finales; attach Gaalipata or Ilahi |
| `paper/` | The paper PDF, LaTeX source, figures, result JSONs and the scripts that generate every number |

## Running it

1. Put your zip of photos and videos in a Google Drive folder and open the notebook made by `pipeline/build_notebook.py` in Colab.
2. Run the analysis: `python3 analyze.py <zip_or_folder> work && python3 sheets.py work`
3. Write a plan (see `plans/`) and render: `python3 render.py work plan.json reel.mp4`
4. Attach your own song. Beat times can be stored in the plan (`beat_times`) or tracked from an audio file.

Requires Python 3, OpenCV, NumPy, Pillow, dlib (`dlib-bin`), `face_recognition`, librosa and ffmpeg (see `requirements.txt`).

## Limitations

- **Single case study:** one camera roll, one timed song, one control.
- **Assumptions behind the sync guarantee:** it is exact relative to the beat map. It inherits any beat-tracker error and assumes audio and video start together.
- **Correspondences, not a study:** the ITU thresholds were measured on broadcast material, and the music-cognition links are correspondences, not a listening study.
- **Uneven screen time:** shot selection was hand-tuned from feedback; equal shots did not give equal attention (see the people finding above).
- **Fragile setup:** the agent ran Colab through a browser, which works but breaks easily.

## Future work

- **Re-perform a score on another song** by swapping its beat map. The Ilahi control would become a second synced reel.
- **Fair screen time as an election.** The planner's exposure term `Σ 1/(1 + shots so far)` has the form of Thiele's sequential proportional approval voting. Shots differ in size and duration, which suggests participatory-budgeting rules such as the Method of Equal Shares.
- **Downbeat and lyric alignment**, and a listening study with viewers.

## Privacy

The raw photos and videos are released which are to be used only after informing the authors or the image owners, the GPS and location metadata stripped. They are attached to the release, not stored in git. Face embeddings and per-person identities are not released: the paper refers to people only by anonymous cluster labels. The songs belong to their rights holders and are included only in the finished reels. If you run this on your own group photos, ask the people in them before posting.

## Citation

```bibtex
@misc{kulkarni2026editthescore,
  title  = {Edit the Score, Not the Pixels: An LLM Agent Builds a Video Editor from Scratch and Delivers Provably Imperceptible Beat Synchronisation},
  author = {Kulkarni, Sujay V},
  year   = {2026},
  note   = {GoodWinSun. https://github.com/SujayKulkarni-2211/claudecodedit}
}
```

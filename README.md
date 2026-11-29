# Edit the Score, Not the Pixels

**An LLM agent built a beat-synchronous reel from a raw camera roll without ever editing a pixel.** The whole edit is a 3.7 kB *score*: which photo goes on which beat, for how many beats. A deterministic renderer performs that score like sheet music.

📄 **Paper:** [`paper/Edit_the_Score_paper.pdf`](paper/Edit_the_Score_paper.pdf) (IEEE format, 8 pages; LaTeX source in [`paper/latex`](paper/latex))

---

## The idea in 30 seconds

- A 2-minute reel is **22.7 GB** of raw frames. Our edit of it is a **3,670-byte plan**, about 6 million times smaller. An AI can read and rewrite the whole plan in one go; it can't do that with 22 GB of frames.
- Every cut in the plan sits on a **half beat** of the song. A video can only change on its next frame, so each cut lands **0–33 ms after the beat**, and the sound always comes first.
- The broadcast standard ITU-R BT.1359 puts the point where viewers start noticing sound-before-picture at about **45 ms**. So the sync is **imperceptible by construction** at any frame rate above **22.2 fps**. The proof is one line: `0 ≤ ⌈f·t⌉/f − t < 1/f`.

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

The pipeline (about 2,250 lines of Python) was written, run and revised over one day by **Claude** (Anthropic) from natural-language direction. Each piece of feedback became an edit of the score or a small code feature. Two examples:
- "Put the DJ dance right before the SADHU MODE flash" became a `lead_clip` on the flash event.
- "Fast-forward the slides" became clips at 3× and 4×, retimed onto the lattice.

The code ran in Google Colab next to the media in Drive. The agent drove the notebook through the browser and read results from compact printouts and frame strips.

## Repository layout

| Path | What it is |
|---|---|
| `pipeline/analyze.py` | Stage 1: ingest the zip and analyse every photo and video |
| `pipeline/sheets.py` | Stage 2: people, duplicates, chapters, labelled contact sheets |
| `pipeline/render.py` | Stage 3: beat map, planner (writes the score), renderer (performs it) |
| `pipeline/dump_score.py` | Export the executed score with beat-map times |
| `pipeline/measure_reel.py` | Measurements used in the paper (cut detection, beat alignment, dataset stats); also contains exploratory selection-rule code not used in the paper |
| `pipeline/build_notebook.py` | Builds the Colab notebook |
| `plans/` | The three published plans (bold, faint and clean finales) |
| `scripts/` | Render the body once plus three finales; attach Gaalipata or Ilahi |
| `paper/` | The paper PDF, LaTeX source, figures, result JSONs and the scripts that generate every number |

## Running it

1. Put your zip of photos and videos in a Google Drive folder and open the notebook made by `pipeline/build_notebook.py` in Colab.
2. Run the analysis: `python3 analyze.py <zip_or_folder> work && python3 sheets.py work`
3. Write a plan (see `plans/`) and render: `python3 render.py work plan.json reel.mp4`
4. Attach your own licensed song. Beat times can be stored in the plan (`beat_times`) or tracked from an audio file.

Requires Python 3, OpenCV, NumPy, Pillow, dlib (`dlib-bin`), `face_recognition`, librosa and ffmpeg (see `requirements.txt`).

## Limitations

- **Single case study:** one camera roll, one timed song, one control.
- **Assumptions behind the sync guarantee:** it is exact relative to the beat map. It inherits any beat-tracker error and assumes audio and video start together.
- **Correspondences, not a study:** the ITU thresholds were measured on broadcast material, and the music-cognition links are correspondences, not a listening study.
- **Uneven screen time:** shot selection was hand-tuned from feedback, and the reel visibly gives some people more of it. Fair screen time is future work (see below).
- **Fragile setup:** the agent ran Colab through a browser, which works but breaks easily.

## Future work

- **Re-perform a score on another song** by swapping its beat map. The Ilahi control would become a second synced reel.
- **Fair screen time as an election.** The planner's exposure term `Σ 1/(1 + shots so far)` has the form of Thiele's sequential proportional approval voting. Shots differ in size and duration, which suggests participatory-budgeting rules such as the Method of Equal Shares.
- **Downbeat and lyric alignment**, and a listening study with viewers.

## Privacy

No photos, videos, face embeddings, per-item file lists or song audio are in this repository. People are referred to only by anonymous cluster labels. Face embeddings are computed at run time and never stored here. If you run this on group photos, ask the people in them before posting.

## Citation

```bibtex
@misc{kulkarni2026editthescore,
  title  = {Edit the Score, Not the Pixels: An LLM Agent That Builds and Performs a Beat-Synchronous Montage from a Raw Camera Roll},
  author = {Kulkarni, Sujay V},
  year   = {2026},
  note   = {GoodWinSun. https://github.com/SujayKulkarni-2211/edit-the-score}
}
```

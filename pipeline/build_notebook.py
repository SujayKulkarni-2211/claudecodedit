#!/usr/bin/env python3
"""Builds GoodWinSun_Montage.ipynb, embedding analyze.py / sheets.py / render.py."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def md(src):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': src}


def code(src):
    return {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': src}


def writefile(name):
    return code(f'%%writefile /content/montage/{name}\n' + (HERE / name).read_text())


cells = [
    md("""# GoodWinSun montage editor

Turns the whole **fkcci party** Drive folder (photos + videos, any number) into a beat-cut Instagram montage.

**How to run**
1. `Runtime → Run all` once. Step 1 analyses everything and downloads **review.zip** (a few MB). Send that zip to Claude in chat.
2. Claude sends back **plan.json** (captions, chapters, song timing). Put it in the Drive folder (or upload it when Step 2 asks), then run the **Step 2** cells.
3. The finished MP4 lands in the Drive folder and downloads automatically.

Nothing in your Drive folder is modified or deleted; everything is worked on as a copy in `/content`."""),
    code("""# ---- settings ----
DRIVE_FOLDER = '/content/drive/MyDrive/fkcci party'   # folder with your photos / videos / zips
WORK = '/content/work'
"""),
    code("""# ---- setup (about 1-2 min) ----
from google.colab import drive
drive.mount('/content/drive')
!mkdir -p /content/montage/fonts /content/media
!pip -q install dlib-bin face_recognition_models pillow-heif tqdm
!pip -q install --no-deps face_recognition
try:
    import face_recognition, dlib
    print('face recognition ready')
except Exception as e:
    print('prebuilt dlib failed (', e, ') - compiling dlib, this takes ~10 min')
    !pip -q install dlib
for f in ['ofl/bebasneue/BebasNeue-Regular.ttf', 'ofl/poppins/Poppins-SemiBold.ttf',
          'ofl/poppins/Poppins-Bold.ttf', 'ofl/poppins/Poppins-ExtraBold.ttf']:
    name = f.split('/')[-1]
    !wget -q -O /content/montage/fonts/{name} https://github.com/google/fonts/raw/main/{f}
!ls -la /content/montage/fonts
"""),
    md('### Pipeline code (just run these cells)'),
    writefile('analyze.py'),
    writefile('sheets.py'),
    writefile('render.py'),
    md('## Step 1: copy media from Drive and analyse everything'),
    code("""import os, shutil, sys, zipfile
sys.path.insert(0, '/content/montage')
from analyze import safe_extract, IMG_EXT, VID_EXT
from pathlib import Path

src = Path(DRIVE_FOLDER)
dst = Path('/content/media')
n_zip = n_file = 0
for p in sorted(src.rglob('*')):
    if not p.is_file():
        continue
    ext = p.suffix.lower()
    rel = p.relative_to(src)
    if ext == '.zip':
        out = dst / rel.with_suffix('')
        if not out.exists():
            print('unzipping', rel); safe_extract(p, out)
        n_zip += 1
    elif ext in IMG_EXT or ext in VID_EXT:
        out = dst / rel
        if not out.exists():
            out.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p, out)
        n_file += 1
print(f'{n_zip} zips extracted, {n_file} loose files copied')
"""),
    code("""!cd /content/montage && python3 analyze.py /content/media {WORK}
!cd /content/montage && python3 sheets.py {WORK}
"""),
    code("""from google.colab import files
shutil.copy(f'{WORK}/review.zip', f'{DRIVE_FOLDER}/review.zip')
files.download(f'{WORK}/review.zip')
print('review.zip downloaded (and saved to the Drive folder). Send it to Claude.')
"""),
    md("""## Step 2: render the montage
Run after you have **plan.json** from Claude. Put the song MP3 in the Drive folder too if Claude's plan.json mentions one (it is only used to time the cuts; the main MP4 stays silent for Instagram)."""),
    code("""import json, os
plan_path = f'{DRIVE_FOLDER}/plan.json'
if not os.path.exists(plan_path):
    from google.colab import files
    up = files.upload()            # choose plan.json
    plan_path = '/content/' + next(iter(up))
plan = json.load(open(plan_path))
if plan.get('audio') and not os.path.isabs(plan['audio']):
    plan['audio'] = f"{DRIVE_FOLDER}/{plan['audio']}"
json.dump(plan, open('/content/plan.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in plan.items() if k not in ('captions', 'chapters')}, indent=1))
"""),
    code("""# quick half-size preview (optional, ~1 min)
!cd /content/montage && python3 render.py {WORK} /content/plan.json /content/preview.mp4 --preview
from IPython.display import Video
Video('/content/preview.mp4', embed=True, width=360)
"""),
    code("""# full-quality render
!cd /content/montage && python3 render.py {WORK} /content/plan.json /content/GoodWinSun_montage.mp4
import glob, shutil
from google.colab import files
for f in glob.glob('/content/GoodWinSun_montage*'):
    shutil.copy(f, DRIVE_FOLDER)
    if f.endswith('.mp4'):
        files.download(f)
print('saved to', DRIVE_FOLDER)
"""),
]

nb = {'cells': cells, 'metadata': {'kernelspec': {'name': 'python3', 'display_name': 'Python 3'},
                                   'language_info': {'name': 'python'}, 'colab': {'provenance': []}},
      'nbformat': 4, 'nbformat_minor': 0}
out = HERE / 'GoodWinSun_Montage.ipynb'
out.write_text(json.dumps(nb, indent=1))
print('wrote', out)

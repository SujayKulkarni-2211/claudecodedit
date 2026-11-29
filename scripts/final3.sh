#!/bin/bash
# Gaalipata cut (2:01, beat-detected from galipata_cut.mp3) x three endings
set -e
cd /content/montage
W=/content/work
D="/content/drive/MyDrive/fkcci party"
s=galipata
echo "== body =="
python3 render.py $W plan_${s}_faint.json /content/body_$s.mp4 --part=body 2>&1 | grep -v rendering:
python3 -c "
import json;m=json.load(open('/content/body_$s.plan.json'))
print('bpm', m['bpm']); [print(x['type'], x['start'], x['len'], x.get('item', x.get('items'))) for x in m['plan'] if x['type'] in ('clip','flash')]"
for v in bold faint clean; do
  echo "== ending $v =="
  python3 render.py $W plan_${s}_$v.json /content/end_${s}_$v.mp4 --part=outro 2>&1 | grep -v rendering: | head -1
  printf "file '/content/body_$s.mp4'\nfile '/content/end_${s}_$v.mp4'\n" > /content/list_${s}_$v.txt
  ffmpeg -v error -y -f concat -safe 0 -i /content/list_${s}_$v.txt -c copy -movflags +faststart /content/GoodWinSun_${s}_$v.mp4
  cp /content/GoodWinSun_${s}_$v.mp4 "$D/"
done
ffmpeg -v error -y -i /content/GoodWinSun_${s}_faint.mp4 -vf "fps=1,scale=120:-1,tile=12x11" -frames:v 1 /content/strip_$s.jpg
ffprobe -v error -show_entries format=duration -of csv=p=0 /content/GoodWinSun_${s}_faint.mp4
ls -la "$D"/GoodWinSun_${s}_*.mp4

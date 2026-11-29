#!/bin/bash
# Rebuild the Gaalipata cut from its pieces and attach it to the three finished videos.
set -e
C="/content/drive/MyDrive/fkcci party/montage_code_v11"
D="/content/drive/MyDrive/fkcci party"
cat "$C"/galipata_part_00 "$C"/galipata_part_01 "$C"/galipata_part_02 "$C"/galipata_part_03 > /content/galipata_cut.mp3
echo "63dac776cd0cd4ff7e6e337a4ee3020b6a6649d9ad9ba26b5d9143e6d327b741  /content/galipata_cut.mp3" | sha256sum -c -
for v in bold faint clean; do
  ffmpeg -v error -y -i /content/GoodWinSun_galipata_$v.mp4 -i /content/galipata_cut.mp3 \
    -map 0:v -map 1:a -c:v copy -c:a aac -b:a 192k -shortest -movflags +faststart \
    /content/GoodWinSun_galipata_${v}_WITH_SONG.mp4
  cp /content/GoodWinSun_galipata_${v}_WITH_SONG.mp4 "$D/"
done
ls -la "$D"/GoodWinSun_galipata_*.mp4

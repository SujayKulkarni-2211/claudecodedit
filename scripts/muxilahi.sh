#!/bin/bash
# Ilahi version: SAME video as the Gaalipata cut (no re-render), only the audio changes.
# Ilahi plays from the start until 1:55 (or its own end if shorter), fades out,
# and wind takes over until the logo end.
set -e
D="/content/drive/MyDrive/fkcci party"
IL=$(ls "$D"/*[Ii][Ll][Aa][Hh][Ii]*.{mp3,m4a,wav,aac} 2>/dev/null | grep -vi WITH_SONG | head -1)
if [ -z "$IL" ]; then echo "!! put the Ilahi audio in the 'fkcci party' folder (file name containing 'ilahi')"; exit 1; fi
echo "ilahi file: $IL"
VD=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$D/GoodWinSun_galipata_clean.mp4")
ID=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$IL")
IE=$(awk -v a="$ID" 'BEGIN{e=(a<115)?a:115; printf "%.3f", e}')      # music ends at 1:55
FO=$(awk -v e="$IE" 'BEGIN{printf "%.3f", e-2.0}')                     # 2 s music fade-out
WI=$(awk -v e="$IE" 'BEGIN{printf "%.3f", e-2.5}')                     # wind fades in under it
WO=$(awk -v v="$VD" 'BEGIN{printf "%.3f", v-1.2}')
echo "video ${VD}s | ilahi ${ID}s -> music 0..${IE}s, wind ${WI}s..end"
ffmpeg -hide_banner -loglevel error -y -i "$IL" \
  -f lavfi -i "anoisesrc=color=brown:amplitude=0.5:sample_rate=44100:duration=$VD:seed=7" \
  -f lavfi -i "anoisesrc=color=pink:amplitude=0.5:sample_rate=44100:duration=$VD:seed=9" \
  -filter_complex "\
[0:a]aresample=44100,aformat=channel_layouts=stereo,atrim=0:$IE,afade=t=out:st=$FO:d=2.0,apad=whole_dur=$VD[m];\
[1:a]lowpass=f=420,highpass=f=40,volume=eval=frame:volume='0.55+0.45*sin(2*PI*t/6.3)'[w1];\
[2:a]bandpass=f=900:width_type=q:w=0.8,volume=eval=frame:volume='0.10+0.10*sin(2*PI*t/4.1+1.3)'[w2];\
[w1][w2]amix=inputs=2:normalize=0,aformat=channel_layouts=stereo,volume=1.6,afade=t=in:st=$WI:d=3.0,afade=t=out:st=$WO:d=1.2[w];\
[m][w]amix=inputs=2:duration=first:normalize=0,atrim=0:$VD[a]" \
  -map "[a]" -c:a pcm_s16le /content/ilahi_track.wav
for v in bold faint clean; do
  ffmpeg -hide_banner -loglevel error -y -i "$D/GoodWinSun_galipata_$v.mp4" -i /content/ilahi_track.wav \
    -map 0:v -map 1:a -c:v copy -c:a aac -b:a 192k -movflags +faststart "/content/GoodWinSun_ilahi_$v.mp4"
  cp "/content/GoodWinSun_ilahi_$v.mp4" "$D/"
done
ls -l "$D"/GoodWinSun_ilahi_*.mp4

#!/bin/bash
# Dataset sanity: can we decode progvc720 clips inside the container?
set -u
FF=/gdata1/zhaojy/tools/ffmpeg/ffmpeg
D=/gdata1/zhaojy/datasets/progvc720/part_0005
echo "== ffmpeg =="; "${FF}" -version 2>&1 | head -2
echo "== probe =="
for F in $(ls "${D}" | head -2); do
  echo "-- $F"
  "${FF}" -hide_banner -i "${D}/${F}" 2>&1 | grep -E "Duration|Stream #0:0" | head -2
done
echo "== python decoders =="
/opt/conda/bin/python3 - <<'PY'
for mod in ("av", "imageio", "imageio_ffmpeg", "decord", "cv2"):
    try:
        __import__(mod); print("OK  ", mod)
    except Exception as e:
        print("MISS", mod, type(e).__name__)
PY

#!/bin/bash
set -u
FF=/gdata1/zhaojy/tools/ffmpeg/ffmpeg
$FF -hide_banner -version | head -2
$FF -hide_banner -encoders 2>/dev/null | grep -iE "libx265|libx264|hevc" | head -5

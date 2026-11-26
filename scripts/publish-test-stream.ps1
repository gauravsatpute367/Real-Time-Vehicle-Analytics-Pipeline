$ErrorActionPreference = "Stop"

if (-not (Test-Path "data\sample.mp4")) {
    throw "Place a traffic video at data\sample.mp4"
}

ffmpeg -re -stream_loop -1 -i "data\sample.mp4" `
    -c:v libx264 -preset ultrafast -tune zerolatency `
    -g 30 -f rtsp "rtsp://localhost:8554/traffic"

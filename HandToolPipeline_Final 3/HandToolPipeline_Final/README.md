
# Hand–Tool Perception Pipeline (Research Grade)

## Setup
```bash
conda create -n handpipe python=3.10 -y
conda activate handpipe
pip install torch torchvision torchaudio
pip install mediapipe opencv-python open3d yt-dlp
```

## Run
Place a video at:
```
data/sample.mp4
```

Run:
```bash
python pipeline/test_hands_only.py
```

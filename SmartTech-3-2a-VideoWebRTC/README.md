# Adaptive ROI Stream

Streams a webcam as H.264 (WebRTC) to a browser, tracking moving regions.
Few frames per second when idle, 24+ fps when there is lots of motion.

Note: In some cases, your webcam might be providing too few frames to reach 24+ fps. 

## Setup

```
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```
python server.py
```

Open the printed URL (e.g. `http://192.168.x.x:8080`) on your phone, connected to the same Wi-Fi.

Options: 
`--cam 1` (other webcam)
`--cam myvideo.mp4` (stream a video on loop)


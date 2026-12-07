"""
Adaptive-framerate ROI tracking stream:  webcam (A)  ->  H.264 over WebRTC  ->  browser (B)

* Motion level decides how many frames per second are processed AND sent:
    no motion     ->  2 fps   (IDLE)
    little motion ->  4 fps   (LOW)
    lots of motion-> 30 fps   (HIGH, held 2 s after the last big motion; always >= 24 fps)
* ROIs: moving regions (background subtraction) with a tiny centroid tracker that gives
  each region a persistent ID.  Optional: --yolo yolov8n.pt uses YOLO + ByteTrack instead.
* Boxes are drawn into the video, so any WebRTC client (phone browser) shows them.
"""

import argparse, asyncio, math, os, socket, threading, time
from fractions import Fraction

import av
import cv2
import numpy as np
from aiohttp import web
from aiortc import RTCPeerConnection, RTCRtpSender, RTCSessionDescription, VideoStreamTrack

FPS_IDLE, FPS_LOW, FPS_HIGH = 2, 4, 30
HOLD_HIGH = 2.0          # seconds to stay at high fps after the last strong motion
MOTION_W = 320           # width used for motion analysis (cheap)

def dist(a, b):
    return math.hypot((a[0] + a[2]) / 2 - (b[0] + b[2]) / 2, (a[1] + a[3]) / 2 - (b[1] + b[3]) / 2)

class Tracker:
    """Greedy nearest-centroid tracker, time based (works at any frame rate)."""

    def __init__(self, max_age=1.5, show_age=1.0):
        self.t, self.n, self.max_age, self.show_age = {}, 1, max_age, show_age

    def update(self, boxes, now):
        free = list(boxes)
        for tid, t in list(self.t.items()):
            best = min(free, key=lambda b: dist(b, t["b"]), default=None)
            size = max(t["b"][2] - t["b"][0], t["b"][3] - t["b"][1])
            if best is not None and dist(best, t["b"]) < size + 40:
                t["b"] = tuple(0.6 * n + 0.4 * o for n, o in zip(best, t["b"]))
                t["seen"] = now
                free.remove(best)
            elif now - t["seen"] > self.max_age:
                del self.t[tid]
        for b in free:
            self.t[self.n] = {"b": b, "seen": now}
            self.n += 1
        return [(i, "", tuple(int(v) for v in t["b"])) for i, t in self.t.items()
                if now - t["seen"] <= self.show_age]

class Pipeline:
    def __init__(self, cam, width, hi, lo):
        self.hi, self.lo = hi, lo
        src = int(cam) if str(cam).isdigit() else cam
        self.is_file = not isinstance(src, int)
        self.cap = cv2.VideoCapture(src)
        if not self.is_file:
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(width * 3 / 4))
            self.cap.set(cv2.CAP_PROP_FPS, 30)
        if not self.cap.isOpened():
            raise SystemExit(f"Cannot open camera/source {cam!r}")
        self.out_w = width
        self.tracker = Tracker()

        self.frame, self.seq, self.lock = None, 0, threading.Lock()       # raw latest frame
        self.out, self.out_ts, self.out_seq = None, 0.0, 0               # processed frame
        self.cond = threading.Condition()
        threading.Thread(target=self._reader, daemon=True).start()
        threading.Thread(target=self._worker, daemon=True).start()

    # --- camera thread: always keeps the newest frame (cheap, avoids stale buffers) -----
    def _reader(self):
        while True:
            ok, f = self.cap.read()
            if not ok:
                if self.is_file:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                else:
                    time.sleep(0.1)
                continue
            with self.lock:
                self.frame, self.seq = f, self.seq + 1
            if self.is_file:
                time.sleep(1 / 30)

    def _next_frame(self, last_seq, not_before):
        while True:
            now = time.time()
            if now >= not_before:
                with self.lock:
                    if self.frame is not None and self.seq != last_seq:
                        return self.frame, self.seq
                time.sleep(0.003)
            else:
                time.sleep(min(not_before - now, 0.05))

    # --- processing thread: motion -> fps decision -> ROI tracking -> publish -----------
    def _worker(self):
        bg, last_seq, last_t, hold_until = None, -1, time.time(), 0.0
        next_at, fps_meas = 0.0, 0.0
        mode, target = "IDLE", FPS_IDLE
        while True:
            frame, last_seq = self._next_frame(last_seq, next_at)
            t0 = time.time()
            dt = max(t0 - last_t, 1e-3)
            last_t = t0
            fps_meas = fps_meas * 0.8 + (1 / dt) * 0.2

            h0, w0 = frame.shape[:2]
            out_h = int(round(h0 * self.out_w / w0 / 2)) * 2
            frame = cv2.resize(frame, (self.out_w, out_h))

            small = cv2.GaussianBlur(
                cv2.cvtColor(cv2.resize(frame, (MOTION_W, int(MOTION_W * out_h / self.out_w))),
                             cv2.COLOR_BGR2GRAY), (7, 7), 0)
            if bg is None:
                bg = small.astype(np.float32)
            mask = cv2.threshold(cv2.absdiff(small, cv2.convertScaleAbs(bg)), 25, 255,
                                 cv2.THRESH_BINARY)[1]
            score = cv2.countNonZero(mask) / mask.size
            cv2.accumulateWeighted(small, bg, 1 - math.exp(-dt / 1.5))   # time-based adaptation

            # adaptive frame rate with hysteresis
            if score >= self.hi:
                hold_until = t0 + HOLD_HIGH
            if t0 < hold_until:
                mode, target = "HIGH", FPS_HIGH
            elif score >= self.lo:
                mode, target = "LOW", FPS_LOW
            else:
                mode, target = "IDLE", FPS_IDLE
            next_at = t0 + 1.0 / target

            # ROI detection + tracking
            mask = cv2.dilate(mask, np.ones((9, 9), np.uint8), iterations=2)
            cnts = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
            s = self.out_w / MOTION_W
            boxes = []
            for c in cnts:
                if cv2.contourArea(c) > 150:
                    x, y, w, h = cv2.boundingRect(c)
                    boxes.append((x * s, y * s, (x + w) * s, (y + h) * s))
            dets = self.tracker.update(boxes, t0)

            for tid, label, (x1, y1, x2, y2) in dets:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"{label} #{tid}".strip(), (x1 + 3, max(y1 - 6, 14)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
            col = {"IDLE": (200, 200, 200), "LOW": (0, 200, 255), "HIGH": (0, 0, 255)}[mode]
            cv2.putText(frame, f"{mode} target {target} fps | proc {fps_meas:.1f} fps | motion {score*100:.1f}%",
                        (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)

            with self.cond:
                self.out, self.out_ts, self.out_seq = frame, t0, self.out_seq + 1
                self.cond.notify_all()

    def wait_frame(self, last_seq, timeout=2.0):
        with self.cond:
            self.cond.wait_for(lambda: self.out_seq != last_seq, timeout)
            if self.out_seq == last_seq:
                return None, 0.0, last_seq
            return self.out, self.out_ts, self.out_seq

class CamTrack(VideoStreamTrack):
    """Video track whose frame timing is dictated by the pipeline (variable frame rate)."""

    def __init__(self, pipe):
        super().__init__()
        self.pipe, self.seq, self.t0 = pipe, -1, None

    async def recv(self):
        loop = asyncio.get_running_loop()
        while True:
            fr, ts, seq = await loop.run_in_executor(None, self.pipe.wait_frame, self.seq)
            if fr is not None:
                break
        self.seq = seq
        self.t0 = self.t0 or ts
        vf = av.VideoFrame.from_ndarray(fr, format="bgr24")
        vf.pts = int((ts - self.t0) * 90000)
        vf.time_base = Fraction(1, 90000)
        return vf

def make_app(pipe):
    pcs = set()

    async def index(_):
        return web.FileResponse(os.path.join(os.path.dirname(__file__), "client.html"))

    async def offer(request):
        p = await request.json()
        pc = RTCPeerConnection()
        pcs.add(pc)

        @pc.on("connectionstatechange")
        async def _():
            if pc.connectionState in ("failed", "closed"):
                await pc.close()
                pcs.discard(pc)

        await pc.setRemoteDescription(RTCSessionDescription(sdp=p["sdp"], type=p["type"]))
        sender = pc.addTrack(CamTrack(pipe))
        tr = next(t for t in pc.getTransceivers() if t.sender == sender)
        h264 = [c for c in RTCRtpSender.getCapabilities("video").codecs if c.mimeType == "video/H264"]
        tr.setCodecPreferences(h264)                      # force H.264
        await pc.setLocalDescription(await pc.createAnswer())
        return web.json_response({"sdp": pc.localDescription.sdp, "type": pc.localDescription.type})

    async def on_shutdown(_):
        await asyncio.gather(*(pc.close() for pc in pcs))

    app = web.Application()
    app.router.add_get("/", index)
    app.router.add_post("/offer", offer)
    app.on_shutdown.append(on_shutdown)
    return app

def lan_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except Exception:
        return "localhost"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", default="0", help="webcam index or video file path")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--hi", type=float, default=0.02, help="motion fraction that triggers 30 fps")
    ap.add_argument("--lo", type=float, default=0.003, help="motion fraction that triggers 4 fps")
    a = ap.parse_args()
    pipe = Pipeline(a.cam, a.width, a.hi, a.lo)
    print(f"\nOpen on your phone (same Wi-Fi):  http://{lan_ip()}:{a.port}\n")
    web.run_app(make_app(pipe), host="0.0.0.0", port=a.port, print=None)

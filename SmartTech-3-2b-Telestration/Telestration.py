import sys
import cv2
import numpy as np

from PyQt6.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton,
    QVBoxLayout, QHBoxLayout, QColorDialog, QInputDialog
)
from PyQt6.QtCore import QTimer, Qt
from PyQt6.QtGui import QImage, QPixmap

class Telestration(QWidget):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("Telestration Studio")
        self.cap = cv2.VideoCapture(0)
        self.previous_gray = None
        self.annotations = []
        self.current = None
        self.tool = "Freehand"
        self.color = (0, 220, 255)
        self.tracking = True

        self.video = QLabel()
        self.video.setFixedSize(800, 600)
        self.video.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video.setText("Starting camera...")

        self.video.mousePressEvent = self.mouse_press
        self.video.mouseMoveEvent = self.mouse_move
        self.video.mouseReleaseEvent = self.mouse_release

        sidebar = QVBoxLayout()
        sidebar.addWidget(QLabel("ANNOTATION TOOLS"))

        for tool in ["Freehand", "Line", "Arrow", "Text"]:
            button = QPushButton(tool)
            button.clicked.connect(
                lambda checked, t=tool: self.select_tool(t)
            )
            sidebar.addWidget(button)

        for name, action in [
            ("Choose color", self.choose_color),
            ("Undo", self.undo),
            ("Clear all", self.annotations.clear),
            ("Toggle tracking", self.toggle_tracking)
        ]: 
            button = QPushButton(name)
            button.clicked.connect(action)
            sidebar.addWidget(button)

        sidebar.addStretch()

        self.status = QLabel("Starting camera...")
        self.tool_label = QLabel("Selected tool: Freehand")

        video_layout = QVBoxLayout()
        video_layout.addWidget(self.video)
        video_layout.addWidget(self.status)
        video_layout.addWidget(self.tool_label)

        content = QHBoxLayout()
        content.addLayout(sidebar)
        content.addLayout(video_layout)

        title = QLabel("Telestration Studio")
        title.setObjectName("title")

        layout = QVBoxLayout(self)
        layout.addWidget(title)
        layout.addWidget(
            QLabel("Real-time video annotation & motion tracking")
        )
        layout.addLayout(content)

        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(30)

    def select_tool(self, tool):
        self.tool = tool
        self.tool_label.setText(f"Selected tool: {tool}")

    def choose_color(self):
        color = QColorDialog.getColor()
        if color.isValid():
            self.color = (
                color.blue(), color.green(), color.red()
            )

    def undo(self):
        if self.annotations:
            self.annotations.pop()

    def toggle_tracking(self):
        self.tracking = not self.tracking

    def mouse_press(self, event):
        if event.button() != Qt.MouseButton.LeftButton:
            return

        point = [event.position().x(), event.position().y()]

        if self.tool == "Text":
            self.timer.stop()
            text, ok = QInputDialog.getText(
                self, "Annotation", "Enter text:"
            )

            if ok and text: 
                self.annotations.append({
                    "type": "Text",
                    "points": [point],
                    "color": self.color,
                    "text": text
                })

            self.timer.start(30)

        else:
            self.current = {
                "type": self.tool,
                "points": [point, point.copy()],
                "color": self.color
            }

    def mouse_move(self, event):
        if self.current is None:
            return

        point = [event.position().x(), event.position().y()]

        if self.current["type"] == "Freehand":
            self.current["points"].append(point)
        else:
            self.current["points"][-1] = point

    def mouse_release(self, event):
        if self.current is not None:
            self.mouse_move(event)
            self.annotations.append(self.current)
            self.current = None

    def track_annotations(self, gray):
        points = cv2.goodFeaturesToTrack(
            self.previous_gray,
            maxCorners=200,
            qualityLevel=0.01,
            minDistance=10
        )

        if points is None or len(points) < 4:
            return False

        new_points, status, _ = cv2.calcOpticalFlowPyrLK(
            self.previous_gray, gray, points, None
        )

        if new_points is None or status is None:
            return False

        old = points[status.ravel() == 1]
        new = new_points[status.ravel() == 1]

        if len(old) < 4:
            return False

        matrix, inliers = cv2.estimateAffinePartial2D(
            old, new, method=cv2.RANSAC
        )

        if matrix is None or inliers is None:
            return False

        if np.count_nonzero(inliers) < 4:
            return False

        for annotation in self.annotations:
            pts = np.array(
                annotation["points"], dtype=np.float32
            ).reshape(-1, 1, 2)

            transformed = cv2.transform(pts, matrix)

            annotation["points"] = (
                transformed.reshape(-1, 2).tolist()
            )

        return True

    def draw_annotation(self, frame, annotation):
        pts = np.array(annotation["points"], dtype=np.int32)
        color = annotation["color"]
        tool = annotation["type"]

        if tool == "Freehand":
            cv2.polylines(frame, [pts], False, color, 3)

        elif tool == "Line":
            cv2.line(
                frame, tuple(pts[0]), tuple(pts[-1]), color, 3
            )

        elif tool == "Arrow":
            cv2.arrowedLine(
                frame, tuple(pts[0]), tuple(pts[-1]),
                color, 3, tipLength=0.15
            )

        elif tool == "Text":
            cv2.putText(
                frame, annotation["text"], tuple(pts[0]),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2
            )

    def update_frame(self):
        success, frame = self.cap.read()

        if not success:
            self.status.setText("Camera unavailable")
            return

        frame = cv2.resize(frame, (800, 600))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        tracked = False

        if self.tracking and self.previous_gray is not None:
            tracked = self.track_annotations(gray)

        self.previous_gray = gray.copy()

        for annotation in self.annotations:
            self.draw_annotation(frame, annotation)

        if self.current is not None:
            self.draw_annotation(frame, self.current)

        if not self.tracking:
            message = "Tracking disabled"
            color = "#9ca3af"
        elif tracked:
            message = "Tracking active | Lucas-Kanade Optical Flow"
            color = "#4ade80"
        else: 
            message = "Tracking waiting for features"
            color = "#facc15"

        self.status.setText(message)
        self.status.setStyleSheet(f"color: {color};")

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape

        image = QImage(
            rgb.data, w, h, ch * w,
            QImage.Format.Format_RGB888
        )

        self.video.setPixmap(QPixmap.fromImage(image))

    def closeEvent(self, event):
        self.timer.stop()
        self.cap.release()
        event.accept()

app = QApplication(sys.argv)
window = Telestration()
window.show()
sys.exit(app.exec())
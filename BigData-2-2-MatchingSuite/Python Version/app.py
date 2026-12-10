"""PySide6 GUI for ROI detection with morphology, segmentation and feature matching.

Run:  python app.py
"""
from __future__ import annotations
import sys
import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFileDialog, QFormLayout, QGroupBox,
    QHBoxLayout, QLabel, QMainWindow, QMessageBox, QPushButton, QScrollArea,
    QSizePolicy, QSlider, QTabWidget, QVBoxLayout, QWidget,
)

import pipeline as pl

def to_pixmap(img: np.ndarray) -> QPixmap:
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    return QPixmap.fromImage(QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888))


class ImageView(QLabel):
    """Label that shows an image scaled to fit while keeping the aspect ratio."""

    def __init__(self, placeholder: str = ""):
        super().__init__(placeholder)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(320, 240)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self._pix: QPixmap | None = None

    def show_image(self, img: np.ndarray):
        self._pix = to_pixmap(img)
        self._refresh()

    def show_text(self, text: str):
        self._pix = None
        self.clear()
        self.setText(text)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._refresh()

    def _refresh(self):
        if self._pix is not None:
            self.setPixmap(self._pix.scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                            Qt.TransformationMode.SmoothTransformation))

class ParamSlider(QWidget):
    """Slider with a value label. `display` maps the raw value to the shown text."""
    changed = Signal()

    def __init__(self, lo, hi, value, display=str):
        super().__init__()
        self._display = display
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(lo, hi)
        self.slider.setValue(value)
        self.label = QLabel(display(value))
        self.label.setMinimumWidth(52)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.slider)
        layout.addWidget(self.label)
        self.slider.valueChanged.connect(self._on_change)

    def _on_change(self, v):
        self.label.setText(self._display(v))
        self.changed.emit()

    def value(self) -> int:
        return self.slider.value()

class MainWindow(QMainWindow):
    TABS = ["Original", "Segmentation", "Morphology", "ROIs", "Features", "Matching"]

    def __init__(self):
        super().__init__()
        self.setWindowTitle("ROI detection: morphology, segmentation, features")
        self.img: np.ndarray | None = None      # scene image
        self.query: np.ndarray | None = None    # image to look for in the scene
        self.results: list[np.ndarray | None] = [None] * len(self.TABS)

        # Re-run the pipeline shortly after the last control change (debounce)
        self.timer = QTimer(singleShot=True, interval=60)
        self.timer.timeout.connect(self.process)

        self._build_ui()
        self.statusBar().showMessage("Open an image to begin.")

    # UI
    def _build_ui(self):
        # file buttons
        btn_open = QPushButton("Open image…")
        btn_query = QPushButton("Open query image…")
        btn_save = QPushButton("Save current view…")
        btn_open.clicked.connect(self.open_image)
        btn_query.clicked.connect(self.open_query)
        btn_save.clicked.connect(self.save_view)

        # preprocessing
        self.blur = ParamSlider(0, 10, 2, lambda v: str(2 * v + 1))
        pre_box = self._group("Preprocessing", [("Gaussian blur", self.blur)])

        # segmentation
        self.seg_method = self._combo(pl.SEGMENTATION_METHODS)
        self.threshold = ParamSlider(0, 255, 127)
        self.threshold.setEnabled(False)
        self.invert = QCheckBox("Invert (dark objects)")
        self.seg_method.currentTextChanged.connect(
            lambda t: self.threshold.setEnabled(t == "Manual threshold"))
        seg_box = self._group("Segmentation", [
            ("Method", self.seg_method), ("Threshold", self.threshold), ("", self.invert)])

        # morphology
        self.morph_op = self._combo(list(pl.MORPH_OPS), "Opening")
        self.kernel_shape = self._combo(list(pl.KERNEL_SHAPES), "Ellipse")
        self.kernel_size = ParamSlider(0, 10, 2, lambda v: str(2 * v + 1))
        self.iterations = ParamSlider(1, 10, 1)
        morph_box = self._group("Morphology", [
            ("Operation", self.morph_op), ("Kernel shape", self.kernel_shape),
            ("Kernel size", self.kernel_size), ("Iterations", self.iterations)])

        # ROIs
        self.min_area = ParamSlider(0, 500, 20, lambda v: f"{v * 10} px")
        roi_box = self._group("Regions of interest", [("Min. area", self.min_area)])

        # features + matching
        self.detector = self._combo(pl.DETECTORS)
        self.max_features = ParamSlider(50, 2000, 500)
        self.restrict = QCheckBox("Only inside ROIs")
        self.restrict.setChecked(True)
        self.ratio = ParamSlider(50, 95, 75, lambda v: f"{v / 100:.2f}")
        feat_box = self._group("Features / matching", [
            ("Detector", self.detector), ("Max features", self.max_features),
            ("", self.restrict), ("Ratio test", self.ratio)])

        # left panel
        panel = QWidget()
        col = QVBoxLayout(panel)
        for w in (btn_open, btn_query, btn_save, pre_box, seg_box, morph_box, roi_box, feat_box):
            col.addWidget(w)
        col.addStretch()
        scroll = QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(350)
        scroll.setMaximumWidth(400)

        # tabs
        self.tabs = QTabWidget()
        self.views = []
        for name in self.TABS:
            view = ImageView("")
            self.views.append(view)
            self.tabs.addTab(view, name)

        central = QWidget()
        layout = QHBoxLayout(central)
        layout.addWidget(scroll)
        layout.addWidget(self.tabs, 1)
        self.setCentralWidget(central)

        # every control triggers a (debounced) re-run
        for w in (self.blur, self.threshold, self.kernel_size, self.iterations,
                  self.min_area, self.max_features, self.ratio):
            w.changed.connect(self.schedule)
        for c in (self.seg_method, self.morph_op, self.kernel_shape, self.detector):
            c.currentIndexChanged.connect(self.schedule)
        for c in (self.invert, self.restrict):
            c.toggled.connect(self.schedule)

    @staticmethod
    def _combo(items, current=None):
        c = QComboBox()
        c.addItems(items)
        if current:
            c.setCurrentText(current)
        return c

    @staticmethod
    def _group(title, rows):
        box = QGroupBox(title)
        form = QFormLayout(box)
        for label, widget in rows:
            form.addRow(label, widget)
        return box

    # file actions
    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open image", "",
                                              "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)")
        if path and self._try_load(path, 800, "img"):
            self.process()

    def open_query(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open query image", "",
                                              "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)")
        if path and self._try_load(path, 400, "query"):
            self.tabs.setCurrentIndex(self.TABS.index("Matching"))
            self.process()

    def _try_load(self, path, max_side, attr) -> bool:
        try:
            setattr(self, attr, pl.load_image(path, max_side))
            return True
        except ValueError as e:
            QMessageBox.warning(self, "Error", str(e))
            return False

    def save_view(self):
        i = self.tabs.currentIndex()
        if self.results[i] is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save view", f"{self.TABS[i].lower()}.png",
                                              "PNG (*.png);;JPEG (*.jpg)")
        if path:
            pl.save_image(path, self.results[i])

    # pipeline
    def schedule(self, *_):
        self.timer.start()

    def process(self):
        if self.img is None:
            return
        img = self.img

        gray_blur = pl.preprocess(img, 2 * self.blur.value() + 1)
        seg = pl.segment(gray_blur, self.seg_method.currentText(),
                         self.threshold.value(), self.invert.isChecked())
        morph = pl.morphology(seg, self.morph_op.currentText(), self.kernel_shape.currentText(),
                              2 * self.kernel_size.value() + 1, self.iterations.value())
        contours, boxes, roi_mask = pl.find_rois(morph, self.min_area.value() * 10)
        roi_vis = pl.draw_rois(img, contours, boxes)

        detector = self.detector.currentText()
        n = self.max_features.value()
        mask = roi_mask if self.restrict.isChecked() else None
        kps, _ = pl.detect(pl.preprocess(img), detector, n, mask)
        feat_vis = cv2.drawKeypoints(img, kps, None, (0, 255, 0),
                                     cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

        status = f"{len(boxes)} ROIs | {len(kps)} {detector} keypoints"
        match_vis = None
        if self.query is not None:
            res = pl.match_query(self.query, img, detector, n, self.ratio.value() / 100, mask)
            match_vis = pl.draw_match_result(self.query, img, res)
            n_in = int(res.inliers.sum()) if res.inliers is not None else 0
            found = "query FOUND" if res.homography is not None else "query not found"
            status += f" | {len(res.good)} good matches, {n_in} inliers → {found}"

        self.results = [img, seg, morph, roi_vis, feat_vis, match_vis]
        for view, result in zip(self.views, self.results):
            if result is not None:
                view.show_image(result)
            else:
                view.show_text("Load a query image to see matches.")
        self.statusBar().showMessage(status)

def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.resize(1250, 780)
    window.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()

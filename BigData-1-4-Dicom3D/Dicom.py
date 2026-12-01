import SimpleITK as sitk
import numpy as np
import pyvista as pv

from sklearn.cluster import (
    KMeans,
    DBSCAN,
    Birch,
    AgglomerativeClustering as WARD
)

from pyvistaqt import QtInteractor
from PyQt6.QtCore import Qt

from PyQt6.QtWidgets import (
    QApplication,
    QMainWindow,
    QVBoxLayout,
    QWidget,
    QPushButton,
    QFileDialog,
    QSlider,
    QLabel
)

from sklearn.neighbors import KNeighborsClassifier
from scipy.ndimage import zoom

from PyQt6.QtWidgets import (
    QHBoxLayout,
    QComboBox,
    QCheckBox,
    QTextEdit,
    QMessageBox
)

def load_dicom_series(folder):
    reader = sitk.ImageSeriesReader()
    series_ids = reader.GetGDCMSeriesIDs(folder)

    if not series_ids:
        raise ValueError("No DICOM series found")
    
    files = reader.GetGDCMSeriesFileNames(
        folder, series_ids[0]
        )
    
    reader.SetFileNames(files)
    image = reader.Execute()

    volume = sitk.GetArrayFromImage(image)         
    spacing = image.GetSpacing()                 
    origin = image.GetOrigin()

    return volume, spacing, origin, image

def resize_volume(volume, max_size=48):
    scale = min(
        1.0,
        max_size / max(volume.shape)
    )

    factors = [scale] * 3

    small = zoom(
        volume.astype(np.float32),
        factors,
        order=1
    )
    return small

def cluster_volume(volume, algorithm, n_clusters=3):
    small = resize_volume(volume)
    X = small.reshape(-1, 1)
    mean = X.mean()
    std = X.std() + 1e-8
    X = (X - mean) / std

    if algorithm == "KMeans":
        model = KMeans(
            n_clusters=n_clusters,
            random_state=42,
            n_init=10
        )
        labels = model.fit_predict(X)

    elif algorithm == "BIRCH":
        model = Birch(
            n_clusters=n_clusters,
            threshold=0.5
        )
        labels = model.fit_predict(X)

    elif algorithm in ("WARD", "DBSCAN"):
        rng = np.random.default_rng(42)
        sample_size = min(2500, len(X))
        indices = rng.choice(
            len(X),
            sample_size,
            replace=False
        )
        sample = X[indices]

        if algorithm == "WARD":
            model = WARD(
                n_clusters=n_clusters,
                linkage="ward"
            )
            sample_labels = model.fit_predict(sample)

        else:
            model = DBSCAN(
                eps=0.15,
                min_samples=10
            )
            sample_labels = model.fit_predict(sample)

        knn = KNeighborsClassifier(n_neighbors=1)
        knn.fit(sample, sample_labels)
        labels = knn.predict(X)

    else:
        raise ValueError("Unknown clustering algorithm")

    result = labels.reshape(small.shape)
    indices = [
        np.minimum(
            (np.arange(original) * reduced / original).astype(int),
            reduced - 1
        )
        for original, reduced in zip(
            volume.shape, result.shape
        )
    ]

    fixed = result[np.ix_(*indices)].astype(np.int16)
    return fixed

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Medical Clustering & 3D Viewer")
        self.resize(1400, 900)

        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)

        self.plotter = QtInteractor(self)
        layout.addWidget(self.plotter.interactor)

        btn = QPushButton("Load DICOM Series")
        btn.clicked.connect(self.load_and_show)
        layout.addWidget(btn)

        buttons = QHBoxLayout()
        btn2 = QPushButton("Load Comparison Series")
        btn2.clicked.connect(self.load_comparison)
        buttons.addWidget(btn2)
        btn3= QPushButton("Show Difference")
        btn3.clicked.connect(self.show_difference)
        buttons.addWidget(btn3)
        layout.addLayout(buttons)

        options = QHBoxLayout()
        options.addWidget(QLabel("Algorithm:"))
        self.algorithm = QComboBox()
        self.algorithm.addItems([
            "KMeans",
            "DBSCAN",
            "WARD",
            "BIRCH"
        ])
        options.addWidget(self.algorithm)

        options.addWidget(QLabel("Clusters:"))
        self.cluster_count = QComboBox()
        self.cluster_count.addItems([
            "2", "3", "4", "5", "6"
        ])
        self.cluster_count.setCurrentText("3")
        options.addWidget(self.cluster_count)

        self.run_btn = QPushButton("Run Clustering")
        self.run_btn.clicked.connect(
            self.run_clustering
        )
        options.addWidget(self.run_btn)
        layout.addLayout(options)

        segment_options = QHBoxLayout()
        segment_options.addWidget(
            QLabel("Show cluster:")
        )
        self.cluster_select = QComboBox()
        self.cluster_select.currentIndexChanged.connect(
            self.show_segmentation
        )
        segment_options.addWidget(
            self.cluster_select
        )

        self.overlay = QCheckBox("Overlay original image")
        self.overlay.setChecked(True)
        self.overlay.stateChanged.connect(
            self.show_segmentation
        )

        segment_options.addWidget(self.overlay)
        layout.addLayout(segment_options)

        self.window_low = QSlider(Qt.Orientation.Horizontal)
        self.window_high = QSlider(Qt.Orientation.Horizontal)

        self.window_low.setRange(-1024, 4095)
        self.window_high.setRange(-1024, 4095)
        self.window_low.setValue(200)
        self.window_high.setValue(1800)

        self.label_low = QLabel(f"Color Limit Low ({200})")
        self.label_high = QLabel(f"Color Limit High ({1800})")
        
        layout.addWidget(self.label_low)
        layout.addWidget(self.window_low)
        layout.addWidget(self.label_high)
        layout.addWidget(self.window_high)

        self.window_low.sliderReleased.connect(self.refresh_view)
        self.window_high.sliderReleased.connect(self.refresh_view)

        self.report = QTextEdit()
        self.report.setReadOnly(True)
        self.report.setMaximumHeight(140)
        self.report.setPlaceholderText("Clustering results will appear here...")
        layout.addWidget(self.report)

        self.volume_data = None
        self.prev_grid = None

        self.image_data = None
        self.comparison_data = None
        self.comparison_image = None
        self.current_volume = None
        self.labels = None
        self.difference_mode = False

    def create_grid(self, volume):
        grid = pv.ImageData()
        grid.dimensions = volume.shape[::-1]
        grid.spacing = self.image_data.GetSpacing()
        grid.origin = self.image_data.GetOrigin()
        grid.point_data["intensity"] = (
        volume.astype(np.float32).ravel(order="C")
        )
        return grid
        
    def load_and_show(self):
        folder = QFileDialog.getExistingDirectory(self, "Select DICOM folder")
        if not folder:
            return
        try:
            vol, spacing, origin, image = (load_dicom_series(folder))

            self.volume_data = vol

            self.image_data = image
            self.current_volume = vol
            self.labels = None
            self.difference_mode = False
            self.cluster_select.clear()

            grid = self.create_grid(vol)
            self.prev_grid = grid

            self.update_window()

            self.report.setText(
                f"Volume shape: {vol.shape}\n"
                f"Spacing: {spacing}\n"
                f"Intensity range: "
                f"{vol.min():.1f} to {vol.max():.1f}"
            )

        except Exception as e:
            QMessageBox.critical(
                self,
                "Error",
                str(e)
            )

    def load_comparison(self):
        folder = QFileDialog.getExistingDirectory(
            self,
            "Select comparison DICOM folder"
        )

        if not folder:
            return

        try: 
            vol, spacing, origin, image = (
                load_dicom_series(folder)
            )
            self.comparison_data = vol
            self.comparison_image = image
            self.report.append("\nComparison series loaded")

        except Exception as e:
            QMessageBox.critical(
                self,
                "Error",
                str(e)
            )

    def show_difference(self):
        if (
            self.image_data is None
            or self.comparison_image is None
        ):
            QMessageBox.warning(
                self,
                "Missing data",
                "Load two DICOM series first"
            )
            return

        aligned = sitk.Resample(
            self.comparison_image,
            self.image_data,
            sitk.Transform(),
            sitk.sitkLinear,
            0.0,
            sitk.sitkFloat32
        )

        comparison = sitk.GetArrayFromImage(aligned)
        self.current_volume = (
            self.volume_data.astype(np.float32) - comparison.astype(np.float32)
        )

        self.difference_mode = True
        self.labels = None
        self.cluster_select.clear()
        self.prev_grid = self.create_grid(
            self.current_volume
        )

        self.plotter.clear()
        max_abs = float(
            np.max(np.abs(self.current_volume))
        )

        if max_abs == 0:
            max_abs = 1.0
        
        self.plotter.add_volume(
            self.prev_grid,
            scalars="intensity",
            cmap="coolwarm",
            clim=(-max_abs, max_abs),
            opacity="linear",
            show_scalar_bar=True
        )

        self.plotter.show_grid()
        self.plotter.reset_camera()
        self.report.setText(
            "Difference image created\n"
            "Positive values: first image is brighter\n"
            "Negative values: second image is brighter\n"
            "Run clustering to segment the difference"
        )

    def run_clustering(self):
        if self.current_volume is None:
            QMessageBox.warning(
                self,
                "Missing data",
                "Load DICOM series first"
            )
            return

        algorithm = self.algorithm.currentText()

        n_clusters = int(self.cluster_count.currentText())
        self.run_btn.setEnabled(False)
        self.run_btn.setText("Processing...")

        QApplication.processEvents()

        try:
            self.labels = cluster_volume(
                self.current_volume,
                algorithm,
                n_clusters
            )

            unique, counts = np.unique(
                self.labels,
                return_counts=True
            )

            self.cluster_select.blockSignals(True)
            self.cluster_select.clear()

            for label in unique:
                name = (
                    "Noise (-1)"
                    if algorithm == "DBSCAN" and label == -1
                    else f"Cluster {label}"
                )
                self.cluster_select.addItem(
                    name,
                    int(label)
                )

            self.cluster_select.blockSignals(False)

            total = self.labels.size

            lines = [
                f"Algorithm: {algorithm}",
                f"Requested cluster: {n_clusters}",
                f"Detected labels: {len(unique)}",
                f"Volume shape: {self.labels.shape}",
                ""
            ]

            for label, count in zip(unique, counts):
                percentage = 100 * count / total

                name = (
                    "Noise"
                    if algorithm == "DBSCAN" and label == -1
                    else f"Cluster {label}"
                )

                lines.append(
                    f"{name}: {count:,} voxels "
                    f"({percentage:.2f}%)"
                )

            lines.append(
                "\nNote: Clusters represent intensity groups, "
                "not confirmed anatomical structures"
            )

            self.report.setText("\n".join(lines))

            self.show_segmentation()
        except Exception as e:
            QMessageBox.critical(
                self,
                "Clustering error",
                str(e)
            )

        finally:
            self.run_btn.setEnabled(True)
            self.run_btn.setText("Run clustering")

    def show_segmentation(self, *args):
        if self.labels is None:
            return

        selected = self.cluster_select.currentData()

        if selected is None:
            return

        self.plotter.clear()

        if self.overlay.isChecked():
            low = self.window_low.value()
            high = self.window_high.value()

            if low >= high:
                high = low + 1

            if self.difference_mode:
                max_abs = float(np.max(np.abs(self.current_volume)))
                if max_abs == 0:
                    max_abs = 1.0
                
                cmap = "coolwarm"
                clim = (-max_abs, max_abs)

            else:
                cmap = "bone"
                clim = (low, high)

            self.plotter.add_volume(
                self.prev_grid,
                scalars="intensity",
                cmap=cmap,
                clim=clim,
                opacity="linear",
                opacity_unit_distance=15,
                show_scalar_bar=False
            )
        mask =(
            self.labels == selected
        ).astype(np.uint8)

        if not np.any(mask):
            return

        grid = pv.ImageData()
        grid.dimensions = tuple(
            s + 1 for s in mask.shape[::-1]
        )
        grid.spacing = self.image_data.GetSpacing()
        spacing = np.array(self.image_data.GetSpacing())
        origin = np.array(self.image_data.GetOrigin())
        grid.origin = tuple(origin - spacing / 2)
        grid.cell_data["mask"] = mask.ravel(order="C")

        segmented = grid.threshold(
            0.5,
            scalars="mask"
        )

        surface = segmented.extract_surface()

        if surface.n_points > 0:
            self.plotter.add_mesh(
                surface,
                color="red",
                opacity=0.65,
                smooth_shading=False
            )

        self.plotter.show_grid()
        self.plotter.reset_camera()
        self.plotter.view_isometric()

    def refresh_view(self):
        if self.labels is not None:
            self.show_segmentation()

        elif self.difference_mode:
            self.plotter.render()

        else:
            self.update_window()

    def update_window(self):
        if self.prev_grid is None:
            return

        low = self.window_low.value()
        high = self.window_high.value()

        if low >= high:
            return

        clim = (low, high)

        self.label_low.setText(f"Color Limit low ({low})")
        self.label_high.setText(f"Color Limit high ({high})")

        self.plotter.clear()

        self.plotter.add_volume(
            self.prev_grid,
            scalars="intensity",
            cmap="bone",
            clim=clim,
            opacity="sigmoid_6",
            opacity_unit_distance=8.0,
            shade=True,
            ambient=0.4,
            diffuse=0.7,
            specular=0.2,
            specular_power=15,
            show_scalar_bar=False,
            mapper="gpu"
        )

        self.plotter.show_grid()
        self.plotter.reset_camera()
        self.plotter.view_isometric()
        self.plotter.camera.zoom(1.5)

            
if __name__ == "__main__":
    app = QApplication([])
    window = MainWindow()
    window.show()
    app.exec()
import sys
import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PyQt6.QtCore import QTimer, Qt
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)
from simulator import EEGSimulator, generate_synthetic_eeg, load_eeg_file
from artifact_injection import add_test_artifacts
from simulator import clean_eeg, read_eeg_file

DEFAULT_BDF = "EEG/sub-1_ses-0imagery_task-imagery_run-0_eeg.bdf"


class EEGCanvas(FigureCanvas):
    """Matplotlib canvas embedded inside PyQt6 for rolling EEG waveforms."""

    def __init__(self, n_channels: int = 4, window_sec: float = 5.0, sfreq: float = 256.0):
        self.fig = Figure(figsize=(9, 5), dpi=100)
        super().__init__(self.fig)
        self.ax = self.fig.add_subplot(111)
        self.n_channels = n_channels
        self.window_samples = int(window_sec * sfreq)
        self.sfreq = sfreq
        self.buffer = np.zeros((n_channels, self.window_samples))
        self.lines = []
        self._init_plot([f"Ch {i+1}" for i in range(n_channels)])

    def _init_plot(self, ch_names: list[str]):
        self.ax.clear()
        self.n_channels = len(ch_names)
        self.buffer = np.zeros((self.n_channels, self.window_samples))
        t = np.linspace(-self.window_samples / self.sfreq, 0, self.window_samples)

        self.lines = []
        offset_step = 100.0  # µV vertical spacing between channels
        for i in range(self.n_channels):
            offset = (self.n_channels - 1 - i) * offset_step
            (line,) = self.ax.plot(t, self.buffer[i] + offset, lw=1.0)
            self.lines.append(line)

        self.ax.set_yticks([(self.n_channels - 1 - i) * offset_step for i in range(self.n_channels)])
        self.ax.set_yticklabels(ch_names)
        self.ax.set_ylim(-offset_step, self.n_channels * offset_step)
        self.ax.set_xlabel("Time relative to now (s)")
        self.ax.set_title("Live EEG Stream (First 4 Channels)")
        self.ax.grid(True, alpha=0.3)
        self.fig.tight_layout()
        self.draw()

    def update_data(self, chunk: np.ndarray):
        """Rolls the circular buffer left and appends the newest chunk (in µV)."""
        n_new = chunk.shape[1]
        if n_new >= self.window_samples:
            self.buffer = chunk[: self.n_channels, -self.window_samples :] * 1e6
        else:
            self.buffer = np.roll(self.buffer, -n_new, axis=1)
            self.buffer[:, -n_new:] = chunk[: self.n_channels, :] * 1e6

        offset_step = 100.0
        for i, line in enumerate(self.lines):
            offset = (self.n_channels - 1 - i) * offset_step
            line.set_ydata(self.buffer[i] + offset)

        self.draw_idle()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Motor Imagery EEG Simulator (PyQt6)")
        self.resize(1000, 680)

        self.chunk_duration = 0.25  # 250 ms updates for smooth GUI rendering
        self.simulator = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._on_timer_tick)

        self._setup_ui()
        self._load_default_data()

    def _setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)

        # Top control bar
        controls = QHBoxLayout()

        self.source_combo = QComboBox()
        self.source_combo.addItems(["BioSemi BDF Recording", "Synthetic EEG"])
        self.source_combo.currentTextChanged.connect(self._on_source_changed)
        controls.addWidget(QLabel("Source:"))
        controls.addWidget(self.source_combo)

        self.browse_btn = QPushButton("Load BDF...")
        self.browse_btn.clicked.connect(self._browse_file)
        controls.addWidget(self.browse_btn)

        self.start_btn = QPushButton("Start")
        self.start_btn.clicked.connect(self._start_stream)
        controls.addWidget(self.start_btn)

        self.stop_btn = QPushButton("Pause")
        self.stop_btn.clicked.connect(self._pause_stream)
        self.stop_btn.setEnabled(False)
        controls.addWidget(self.stop_btn)

        self.reset_btn = QPushButton("Reset")
        self.reset_btn.clicked.connect(self._reset_stream)
        controls.addWidget(self.reset_btn)

        controls.addWidget(QLabel("Speed:"))
        self.speed_slider = QSlider(Qt.Orientation.Horizontal)
        self.speed_slider.setRange(1, 4)  # 1x to 4x speed
        self.speed_slider.setValue(1)
        self.speed_slider.setFixedWidth(100)
        self.speed_slider.valueChanged.connect(self._update_timer_interval)
        controls.addWidget(self.speed_slider)

        self.speed_label = QLabel("1x")
        controls.addWidget(self.speed_label)
        controls.addStretch()
        main_layout.addLayout(controls)

        
        self.speed_label2 = QLabel("TESTE")
        controls.addWidget(self.speed_label2)
        controls.addStretch()
        main_layout.addLayout(controls)

        # Metrics bar
        metrics = QHBoxLayout()
        self.status_label = QLabel("Status: Ready")
        self.time_label = QLabel("Time: 0.00 s")
        self.mu_label = QLabel("Mu (8–12 Hz): 0.00 µV²/Hz")
        self.beta_label = QLabel("Beta (13–30 Hz): 0.00 µV²/Hz")

        for lbl in (self.status_label, self.time_label, self.mu_label, self.beta_label):
            lbl.setStyleSheet("font-weight: bold; padding: 6px;")
            metrics.addWidget(lbl)
        main_layout.addLayout(metrics)

        # Waveform canvas
        self.canvas = EEGCanvas(n_channels=4, window_sec=5.0, sfreq=256.0)
        main_layout.addWidget(self.canvas)

    def _load_default_data(self):
        try:
            self.status_label.setText("Status: Loading BDF...")
            QApplication.processEvents()
            raw = read_eeg_file(DEFAULT_BDF)
            raw, self.truth = add_test_artifacts(raw)
            raw = clean_eeg(raw)
            self._init_simulator(raw, "Loaded BioSemi BDF")
        except Exception as e:
            self.status_label.setText(f"BDF load failed ({e}), using Synthetic")
            raw = generate_synthetic_eeg(duration=30.0)
            self._init_simulator(raw, "Loaded Synthetic EEG")

    def _init_simulator(self, raw, status_msg: str):
        self._pause_stream()
        self.simulator = EEGSimulator(raw=raw, chunk_duration=self.chunk_duration)
        display_channels = self.simulator.ch_names[:4]
        self.canvas.sfreq = self.simulator.sfreq
        self.canvas.window_samples = int(5.0 * self.simulator.sfreq)
        self.canvas._init_plot(display_channels)
        self.time_label.setText("Time: 0.00 s")
        self.status_label.setText(f"Status: {status_msg} ({self.simulator.sfreq:.0f} Hz)")

    def _on_source_changed(self, text: str):
        if text == "Synthetic EEG":
            raw = generate_synthetic_eeg(duration=30.0)
            self._init_simulator(raw, "Loaded Synthetic EEG")
        else:
            self._load_default_data()

    def _browse_file(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Open BioSemi BDF File", "EEG", "BDF Files (*.bdf);;All Files (*)"
        )
        if file_path:
            raw = load_eeg_file(file_path)
            self._init_simulator(raw, f"Loaded {file_path.split('/')[-1]}")

    def _update_timer_interval(self):
        speed = self.speed_slider.value()
        self.speed_label.setText(f"{speed}x")
        if self.timer.isActive():
            interval_ms = int((self.chunk_duration * 1000) / speed)
            self.timer.start(max(10, interval_ms))

    def _start_stream(self):
        if self.simulator is None:
            return
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.status_label.setText("Status: Streaming...")
        self._update_timer_interval()
        interval_ms = int((self.chunk_duration * 1000) / self.speed_slider.value())
        self.timer.start(max(10, interval_ms))

    def _pause_stream(self):
        self.timer.stop()
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.status_label.setText("Status: Paused")

    def _reset_stream(self):
        self._pause_stream()
        if self.simulator:
            self.simulator.reset()
            self.canvas._init_plot(self.simulator.ch_names[:4])
            self.time_label.setText("Time: 0.00 s")
            self.mu_label.setText("Mu (8–12 Hz): 0.00 µV²/Hz")
            self.beta_label.setText("Beta (13–30 Hz): 0.00 µV²/Hz")
            self.status_label.setText("Status: Reset to 0.00 s")

    def _on_timer_tick(self):
        if self.simulator is None:
            return

        t_chunk, d_chunk = self.simulator.get_next_chunk()
        if t_chunk is None or d_chunk is None:
            self._pause_stream()
            self.status_label.setText("Status: End of Recording")
            return

        self.canvas.update_data(d_chunk)
        mu_pwr = self.simulator.compute_band_power(d_chunk, 8.0, 12.0)
        beta_pwr = self.simulator.compute_band_power(d_chunk, 13.0, 30.0)

        self.time_label.setText(f"Time: {t_chunk[-1]:.2f} s")
        self.mu_label.setText(f"Mu (8–12 Hz): {mu_pwr:.2f} µV²/Hz")
        self.beta_label.setText(f"Beta (13–30 Hz): {beta_pwr:.2f} µV²/Hz")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())

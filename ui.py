import random
import sys
import numpy as np
from scipy.signal import welch
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PyQt6.QtCore import QTimer, Qt
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)
from simulator import EEGSimulator, generate_synthetic_eeg
from artifact_injection import add_test_artifacts
from simulator import read_eeg_file
from live_pipeline import LivePipeline

DEFAULT_BDF = "EEG/sub-1_ses-0imagery_task-imagery_run-0_eeg.bdf"
NUM_DISPLAY_CHANNELS = 4

# np.trapezoid is NumPy 2.0+, np.trapz is older NumPy (removed in NumPy 2.4)
_trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")


class TaskSimulatorWindow(QWidget):
    """Popup window alternating between a 1s fixation cross and a 2s load-adaptive math task."""

    def __init__(self, get_load_state):
        super().__init__()
        self.get_load_state = get_load_state
        self.setWindowTitle("Task Simulator")
        self.resize(480, 320)

        layout = QVBoxLayout(self)

        self.phase_label = QLabel("Fixation")
        self.phase_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.phase_label.setStyleSheet("font-size: 14px; color: #6B7280;")
        layout.addWidget(self.phase_label)

        self.stimulus_label = QLabel("+")
        self.stimulus_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.stimulus_label.setStyleSheet("font-size: 72px; font-weight: bold;")
        layout.addWidget(self.stimulus_label, stretch=1)

        self.load_state_label = QLabel("")
        self.load_state_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.load_state_label.setStyleSheet("font-size: 12px; color: #6B7280;")
        layout.addWidget(self.load_state_label)

        self.phase_timer = QTimer(self)
        self.phase_timer.setSingleShot(True)
        self.phase_timer.timeout.connect(self._advance_phase)

        self._showing_fixation = False
        self._show_fixation()

    def _show_fixation(self):
        self._showing_fixation = True
        self.phase_label.setText("Fixation")
        self.stimulus_label.setText("+")
        self.stimulus_label.setStyleSheet("font-size: 72px; font-weight: bold;")
        self.load_state_label.setText(f"Current load: {self.get_load_state().upper()}")
        self.phase_timer.start(1000)  # 1 second

    def _show_task(self):
        self._showing_fixation = False
        state = self.get_load_state()
        self.load_state_label.setText(f"Current load: {state.upper()}")

        if state == "low":
            base = random.randint(2, 5)
            exp = random.randint(2, 3)
            self.phase_label.setText("Exponent Task (Low Load)")
            self.stimulus_label.setText(f"{base}<sup>{exp}</sup>")
            self.stimulus_label.setStyleSheet("font-size: 64px; font-weight: bold;")
        elif state == "high":
            a = random.randint(2, 9)
            b = random.randint(2, 9)
            self.phase_label.setText("Multiplication Task (High Load)")
            self.stimulus_label.setText(f"{a} × {b}")
            self.stimulus_label.setStyleSheet("font-size: 64px; font-weight: bold;")
        else:
            self.phase_label.setText("Waiting for Baseline Calibration")
            self.stimulus_label.setText("Calibrating...")
            self.stimulus_label.setStyleSheet("font-size: 32px; font-weight: bold; color: #F59E0B;")

        self.phase_timer.start(2000)  # 2 seconds

    def _advance_phase(self):
        if self._showing_fixation:
            self._show_task()
        else:
            self._show_fixation()

    def closeEvent(self, event):
        self.phase_timer.stop()
        super().closeEvent(event)


class CognitiveLoadMonitor:
    """Computes a smoothed, baseline-normalized Frontal Theta / Parietal Alpha index."""

    def __init__(
        self,
        ch_names: list[str],
        sfreq: float,
        window_sec: float = 3.0,
        alpha_ema: float = 0.25,
        z_threshold: float = 1.0,
        baseline_start: float = 0.0,
        baseline_end: float = 15.0,
    ):
        self.ch_names = ch_names
        self.sfreq = sfreq
        self.window_samples = int(window_sec * sfreq)
        self.alpha_ema = alpha_ema
        self.z_threshold = z_threshold
        self.baseline_start = baseline_start
        self.baseline_end = baseline_end

        frontal_names = {"F3", "F4", "Cz", "Fz"}
        parietal_names = {"Pz", "P3", "P4", "P7", "P8", "O1", "Oz", "O2"}
        self.frontal_idx = [i for i, ch in enumerate(ch_names) if ch in frontal_names]
        self.parietal_idx = [i for i, ch in enumerate(ch_names) if ch in parietal_names]

        # Fallback if a synthetic/custom recording uses generic channel names
        if not self.frontal_idx or not self.parietal_idx:
            n_ch = len(ch_names)
            mid = max(1, n_ch // 2)
            self.frontal_idx = list(range(mid))
            self.parietal_idx = list(range(mid, n_ch)) or list(range(n_ch))

        self.reset()

    def set_baseline_window(self, start_sec: float, end_sec: float):
        self.baseline_start = start_sec
        self.baseline_end = max(start_sec + 1.0, end_sec)
        self.reset_calibration()

    def reset_calibration(self):
        self.baseline_samples: list[float] = []
        self.base_mean: float | None = None
        self.base_std: float | None = None
        self.is_calibrated = False

    def reset(self):
        self.buffer = np.zeros((len(self.ch_names), self.window_samples))
        self.smoothed_score: float | None = None
        self.reset_calibration()

    def _band_power(self, data_2d: np.ndarray, low: float, high: float) -> float:
        nperseg = min(self.window_samples, int(2.0 * self.sfreq))
        freqs, psd = welch(data_2d, fs=self.sfreq, nperseg=nperseg, axis=1)
        mask = (freqs >= low) & (freqs <= high)
        return float(np.mean(_trapz(psd[:, mask], freqs[mask], axis=1)))

    def update(self, chunk: np.ndarray, current_time: float,
               good: np.ndarray | None = None) -> tuple[float, float | None, str]:
        """good: optional mask of channels that are OK right now (from the live
        artifact detector). Flagged channels are left out of the index, so a
        noisy electrode is not mistaken for high mental load."""
        n_new = chunk.shape[1]
        if n_new >= self.window_samples:
            self.buffer = chunk[:, -self.window_samples :]
        else:
            self.buffer = np.roll(self.buffer, -n_new, axis=1)
            self.buffer[:, -n_new:] = chunk

        frontal, parietal = self.frontal_idx, self.parietal_idx
        if good is not None:
            frontal = [i for i in frontal if good[i]] or frontal
            parietal = [i for i in parietal if good[i]] or parietal
        theta = self._band_power(self.buffer[frontal], 4.0, 8.0)
        alpha = self._band_power(self.buffer[parietal], 8.0, 12.0)
        raw_cli = float(np.log((theta + 1e-12) / (alpha + 1e-12)))

        if self.smoothed_score is None:
            self.smoothed_score = raw_cli
        else:
            self.smoothed_score = (
                self.alpha_ema * raw_cli + (1.0 - self.alpha_ema) * self.smoothed_score
            )

        # Collect baseline samples while inside the chosen timeframe
        if not self.is_calibrated:
            if self.baseline_start <= current_time <= self.baseline_end:
                self.baseline_samples.append(self.smoothed_score)
                return self.smoothed_score, None, "calibration"
            elif current_time > self.baseline_end and len(self.baseline_samples) >= 2:
                self.base_mean = float(np.mean(self.baseline_samples))
                self.base_std = max(float(np.std(self.baseline_samples)), 1e-6)
                self.is_calibrated = True
            else:
                return self.smoothed_score, None, "calibration"

        z = (self.smoothed_score - self.base_mean) / self.base_std
        state = "high" if z > self.z_threshold else "low"
        return self.smoothed_score, z, state


class EEGCanvas(FigureCanvas):
    """Matplotlib canvas embedded inside PyQt6 for rolling EEG waveforms."""

    def __init__(self, n_channels: int = NUM_DISPLAY_CHANNELS, window_sec: float = 5.0, sfreq: float = 256.0):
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
        self.ax.set_title("Live EEG Stream (Selected Channels)")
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
        self.resize(1020, 760)

        self.chunk_duration = 0.25  # 250 ms updates for smooth GUI rendering
        self.simulator = None
        self.pipeline: LivePipeline | None = None  # live filter + artifact checks
        self.load_monitor: CognitiveLoadMonitor | None = None
        self.current_load_state = "calibration"
        self.task_window: TaskSimulatorWindow | None = None
        self.selected_indices = list(range(NUM_DISPLAY_CHANNELS))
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

        # Channel selector bar
        channels_bar = QHBoxLayout()
        channels_bar.addWidget(QLabel("Display Channels:"))
        self.ch_combos: list[QComboBox] = []
        for i in range(NUM_DISPLAY_CHANNELS):
            channels_bar.addWidget(QLabel(f"Slot {i + 1}:"))
            combo = QComboBox()
            combo.setMinimumWidth(90)
            combo.currentIndexChanged.connect(self._on_channel_selection_changed)
            channels_bar.addWidget(combo)
            self.ch_combos.append(combo)
        channels_bar.addStretch()
        main_layout.addLayout(channels_bar)

        # Baseline timeframe & Cognitive Load indicator bar
        baseline_bar = QHBoxLayout()
        baseline_bar.addWidget(QLabel("Baseline Start (s):"))
        self.base_start_spin = QDoubleSpinBox()
        self.base_start_spin.setRange(0.0, 3600.0)
        self.base_start_spin.setSingleStep(1.0)
        self.base_start_spin.setValue(0.0)
        self.base_start_spin.valueChanged.connect(self._on_baseline_range_changed)
        baseline_bar.addWidget(self.base_start_spin)

        baseline_bar.addWidget(QLabel("End (s):"))
        self.base_end_spin = QDoubleSpinBox()
        self.base_end_spin.setRange(1.0, 3600.0)
        self.base_end_spin.setSingleStep(1.0)
        self.base_end_spin.setValue(15.0)
        self.base_end_spin.valueChanged.connect(self._on_baseline_range_changed)
        baseline_bar.addWidget(self.base_end_spin)

        self.recal_btn = QPushButton("Reset Calibration")
        self.recal_btn.clicked.connect(self._reset_calibration)
        baseline_bar.addWidget(self.recal_btn)

        baseline_bar.addStretch()

        # Load indicator with "task simulator" button directly underneath
        load_col = QVBoxLayout()
        self.load_indicator = QLabel("CALIBRATION")
        self.load_indicator.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.load_indicator.setMinimumWidth(190)
        self._set_load_indicator("calibration", None)
        load_col.addWidget(self.load_indicator)

        self.task_sim_btn = QPushButton("task simulator")
        self.task_sim_btn.clicked.connect(self._open_task_simulator)
        load_col.addWidget(self.task_sim_btn)

        baseline_bar.addLayout(load_col)
        main_layout.addLayout(baseline_bar)

        # Metrics bar
        metrics = QHBoxLayout()
        self.status_label = QLabel("Status: Ready")
        self.time_label = QLabel("Time: 0.00 s")
        self.mu_label = QLabel("Mu (8–12 Hz): 0.00 µV²/Hz")
        self.beta_label = QLabel("Beta (13–30 Hz): 0.00 µV²/Hz")
        self.artifact_label = QLabel("Artifacts: calibrating")
        self.blink_count = 0

        for lbl in (self.status_label, self.time_label, self.mu_label, self.beta_label):
            lbl.setStyleSheet("font-weight: bold; padding: 6px;")
            metrics.addWidget(lbl)
        self.artifact_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.artifact_label.setMinimumWidth(260)
        self.artifact_label.setMaximumHeight(34)
        metrics.addWidget(self.artifact_label)
        self._set_artifact_indicator(None)
        main_layout.addLayout(metrics)

        # Waveform canvas
        self.canvas = EEGCanvas(n_channels=NUM_DISPLAY_CHANNELS, window_sec=5.0, sfreq=256.0)
        main_layout.addWidget(self.canvas)

    def _open_task_simulator(self):
        if self.task_window is None or not self.task_window.isVisible():
            self.task_window = TaskSimulatorWindow(get_load_state=lambda: self.current_load_state)
            self.task_window.show()
        else:
            self.task_window.raise_()
            self.task_window.activateWindow()

    def _set_load_indicator(self, state: str, z_score: float | None):
        self.current_load_state = state
        styles = {
            "calibration": ("CALIBRATION", "#F59E0B", "#1F2937"),  # Amber
            "low": ("LOW LOAD", "#16A34A", "#FFFFFF"),             # Green
            "high": ("HIGH LOAD", "#DC2626", "#FFFFFF"),           # Red
        }
        label, bg, fg = styles.get(state, styles["calibration"])
        text = f"{label} (z={z_score:+.2f})" if z_score is not None else label
        self.load_indicator.setText(text)
        self.load_indicator.setStyleSheet(
            f"background-color: {bg}; color: {fg}; font-weight: bold; "
            f"padding: 6px 12px; border-radius: 6px;"
        )

    def _set_artifact_indicator(self, status: dict | None):
        """Shows the live artifact check: calibrating, OK, blink or bad channels."""
        if status is None or not status["ready"]:
            text, bg, fg = "Artifacts: calibrating", "#F59E0B", "#1F2937"
        elif status["bad"]:
            bad = ", ".join(f"{ch} ({kind})" for ch, kind in status["bad"].items())
            text, bg, fg = f"Bad channel: {bad}", "#DC2626", "#FFFFFF"
        elif status["blink"]:
            text, bg, fg = f"BLINK  (blinks: {self.blink_count})", "#2563EB", "#FFFFFF"
        else:
            text, bg, fg = f"Signal OK  (blinks: {self.blink_count})", "#16A34A", "#FFFFFF"
        self.artifact_label.setText(text)
        self.artifact_label.setStyleSheet(
            f"background-color: {bg}; color: {fg}; font-weight: bold; "
            f"padding: 6px 12px; border-radius: 6px;"
        )

    def _on_baseline_range_changed(self):
        start_sec = self.base_start_spin.value()
        end_sec = self.base_end_spin.value()
        if end_sec <= start_sec:
            end_sec = start_sec + 1.0
            self.base_end_spin.blockSignals(True)
            self.base_end_spin.setValue(end_sec)
            self.base_end_spin.blockSignals(False)

        if self.load_monitor:
            self.load_monitor.set_baseline_window(start_sec, end_sec)
        if self.pipeline:
            self.pipeline.set_rest_window(start_sec, end_sec)
            self._set_artifact_indicator(None)
        self._set_load_indicator("calibration", None)

    def _reset_calibration(self):
        if self.load_monitor:
            self.load_monitor.reset_calibration()
        self._set_load_indicator("calibration", None)

    def _populate_channel_selectors(self, ch_names: list[str]):
        n_total = len(ch_names)
        self.selected_indices = []

        for i, combo in enumerate(self.ch_combos):
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(ch_names)
            default_idx = min(i, n_total - 1) if n_total > 0 else 0
            combo.setCurrentIndex(default_idx)
            combo.blockSignals(False)
            self.selected_indices.append(default_idx)

    def _get_selected_channel_names(self) -> list[str]:
        if not self.simulator:
            return [f"Ch {i + 1}" for i in range(NUM_DISPLAY_CHANNELS)]
        return [self.simulator.ch_names[idx] for idx in self.selected_indices]

    def _on_channel_selection_changed(self):
        if not self.simulator:
            return
        self.selected_indices = [
            combo.currentIndex() for combo in self.ch_combos if combo.currentIndex() >= 0
        ]
        self.canvas._init_plot(self._get_selected_channel_names())

    def _load_default_data(self):
        try:
            self.status_label.setText("Status: Loading BDF...")
            QApplication.processEvents()
            raw = read_eeg_file(DEFAULT_BDF)
            raw, self.truth = add_test_artifacts(raw)
            # No offline filtering here: LivePipeline filters each chunk as it
            # arrives, using only past samples.
            self._init_simulator(raw, "Loaded BioSemi BDF")
        except Exception as e:
            self.status_label.setText(f"BDF load failed ({e}), using Synthetic")
            raw = generate_synthetic_eeg(duration=30.0)
            self._init_simulator(raw, "Loaded Synthetic EEG")

    def _init_simulator(self, raw, status_msg: str):
        self._pause_stream()
        self.simulator = EEGSimulator(raw=raw, chunk_duration=self.chunk_duration)
        self.pipeline = LivePipeline(
            self.simulator.ch_names,
            self.simulator.sfreq,
            rest_start=self.base_start_spin.value(),
            rest_end=self.base_end_spin.value(),
        )
        self.blink_count = 0
        self._set_artifact_indicator(None)
        self.load_monitor = CognitiveLoadMonitor(
            ch_names=self.simulator.ch_names,
            sfreq=self.simulator.sfreq,
            baseline_start=self.base_start_spin.value(),
            baseline_end=self.base_end_spin.value(),
        )
        self._populate_channel_selectors(self.simulator.ch_names)
        self.canvas.sfreq = self.simulator.sfreq
        self.canvas.window_samples = int(5.0 * self.simulator.sfreq)
        self.canvas._init_plot(self._get_selected_channel_names())
        self.time_label.setText("Time: 0.00 s")
        self._set_load_indicator("calibration", None)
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
            raw = read_eeg_file(file_path)  # filtered live by LivePipeline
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
            if self.pipeline:
                self.pipeline.reset()
                self.blink_count = 0
                self._set_artifact_indicator(None)
            if self.load_monitor:
                self.load_monitor.reset()
            self.canvas._init_plot(self._get_selected_channel_names())
            self.time_label.setText("Time: 0.00 s")
            self.mu_label.setText("Mu (8–12 Hz): 0.00 µV²/Hz")
            self.beta_label.setText("Beta (13–30 Hz): 0.00 µV²/Hz")
            self._set_load_indicator("calibration", None)
            self.status_label.setText("Status: Reset to 0.00 s")

    def _on_timer_tick(self):
        if self.simulator is None:
            return

        t_chunk, d_chunk = self.simulator.get_next_chunk()
        if t_chunk is None or d_chunk is None:
            self._pause_stream()
            self.status_label.setText("Status: End of Recording")
            return

        current_time = float(t_chunk[-1])
        # Tasks 2 and 4: causal filter, resting baseline, artifact checks and
        # average reference, all on this chunk only.
        d_chunk, artifact_status = self.pipeline.process(t_chunk, d_chunk)
        self.blink_count += sum(e["type"] == "blink" for e in artifact_status["new_events"])
        self._set_artifact_indicator(artifact_status)
        selected_chunk = d_chunk[self.selected_indices, :]
        self.canvas.update_data(selected_chunk)
        mu_pwr = self.simulator.compute_band_power(d_chunk, 8.0, 12.0)
        beta_pwr = self.simulator.compute_band_power(d_chunk, 13.0, 30.0)

        if self.load_monitor:
            good = self.pipeline.recently_good() if artifact_status["ready"] else None
            _, z_score, state = self.load_monitor.update(d_chunk, current_time, good)
            self._set_load_indicator(state, z_score)

        self.time_label.setText(f"Time: {current_time:.2f} s")
        self.mu_label.setText(f"Mu (8–12 Hz): {mu_pwr:.2f} µV²/Hz")
        self.beta_label.setText(f"Beta (13–30 Hz): {beta_pwr:.2f} µV²/Hz")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
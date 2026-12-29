import re
import time
import zipfile
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyedflib

# ---------------- CONFIG ----------------
SUBJECT_COL = "025"  # Exact column header in the Excel sheets
SFREQ = 1024         # Verify against the dataset README (must match actual sampling rate)
CACHE_DIR = Path("cache")
SAVE_CSV_COPY = False  # Set True if you also want single-subject CSV files in cache/

CHANNELS = [
    "Fp1", "F3", "F7", "C3", "T7", "Pz", "P3", "P7", "O1", "Oz",
    "O2", "P4", "P8", "Cz", "C4", "T8", "F4", "F8", "Fp2", "ECG",
]

WORKBOOKS = [
    ("EO", "EEG\\EEG_ECG_EO.xlsx"),
    ("LW", "EEG\\EEG_ECG_LW.xlsx"),
    ("HW", "EEG\\EEG_ECG_HW.xlsx"),
]
# ----------------------------------------

NS_MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
NS_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
CELL_RE = re.compile(r"^([A-Z]+)(\d+)$")


def log(msg: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def _read_shared_strings(zf: zipfile.ZipFile) -> list[str]:
    if "xl/sharedStrings.xml" not in zf.namelist():
        return []
    strings = []
    with zf.open("xl/sharedStrings.xml") as f:
        for _, elem in ET.iterparse(f, events=("end",)):
            if elem.tag == f"{{{NS_MAIN}}}si":
                text = "".join(t.text or "" for t in elem.iter(f"{{{NS_MAIN}}}t"))
                strings.append(text)
                elem.clear()
    return strings


def _get_sheet_paths(zf: zipfile.ZipFile) -> dict[str, str]:
    with zf.open("xl/workbook.xml") as f:
        wb_root = ET.parse(f).getroot()
    with zf.open("xl/_rels/workbook.xml.rels") as f:
        rels_root = ET.parse(f).getroot()

    rid_to_target = {}
    for rel in rels_root:
        rid = rel.attrib.get("Id")
        target = rel.attrib.get("Target", "").lstrip("/")
        if not target.startswith("xl/"):
            target = f"xl/{target}"
        rid_to_target[rid] = target

    sheet_map = {}
    for sheet in wb_root.iter(f"{{{NS_MAIN}}}sheet"):
        name = sheet.attrib["name"]
        rid = sheet.attrib[f"{{{NS_REL}}}id"]
        sheet_map[name] = rid_to_target[rid]
    return sheet_map


def _cell_value(cell: ET.Element, shared_strings: list[str]) -> str | None:
    ctype = cell.attrib.get("t")
    if ctype == "inlineStr":
        return "".join(t.text or "" for t in cell.iter(f"{{{NS_MAIN}}}t"))
    v_elem = cell.find(f"{{{NS_MAIN}}}v")
    if v_elem is None or v_elem.text is None:
        return None
    if ctype == "s":
        return shared_strings[int(v_elem.text)]
    return v_elem.text


def extract_subject_from_xlsx(xlsx_path: str, sub_col: str, channels: list[str]) -> np.ndarray:
    t0 = time.perf_counter()
    log(f"Opening {xlsx_path}...")

    with zipfile.ZipFile(xlsx_path, "r") as zf:
        shared_strings = _read_shared_strings(zf)
        sheet_paths = _get_sheet_paths(zf)
        channel_arrays: list[np.ndarray] = []

        for idx, ch in enumerate(channels, start=1):
            ch_t0 = time.perf_counter()
            if ch not in sheet_paths:
                raise KeyError(f"Sheet '{ch}' not found in {xlsx_path}")

            target_col_letters = None
            values: dict[int, float] = {}
            max_row = 1

            with zf.open(sheet_paths[ch]) as f:
                for _, elem in ET.iterparse(f, events=("end",)):
                    if elem.tag != f"{{{NS_MAIN}}}c":
                        continue

                    ref = elem.attrib.get("r", "")
                    m = CELL_RE.match(ref)
                    if not m:
                        elem.clear()
                        continue

                    col_letters, row_str = m.group(1), m.group(2)
                    row_num = int(row_str)

                    if row_num == 1:
                        raw_hdr = _cell_value(elem, shared_strings)
                        hdr = raw_hdr.strip() if raw_hdr is not None else ""
                        if hdr == sub_col:
                            target_col_letters = col_letters
                    elif target_col_letters is not None and col_letters == target_col_letters:
                        raw_val = _cell_value(elem, shared_strings)
                        if raw_val not in (None, ""):
                            try:
                                values[row_num] = float(raw_val)
                                if row_num > max_row:
                                    max_row = row_num
                            except ValueError:
                                pass

                    elem.clear()

            if target_col_letters is None:
                raise ValueError(f"Subject column '{sub_col}' not found in sheet '{ch}' of {xlsx_path}")

            # Build dense array with NaN for missing/blank rows
            n_samples = max(0, max_row - 1)
            arr = np.full(n_samples, np.nan, dtype=np.float64)
            for r_num, val in values.items():
                arr[r_num - 2] = val

            channel_arrays.append(arr)
            dt = time.perf_counter() - ch_t0
            log(f"  [{idx:02d}/{len(channels)}] {ch:<4s} -> {len(values):,} valid / {n_samples:,} rows ({dt:.1f}s)")

    min_len = min(len(a) for a in channel_arrays)
    if min_len == 0:
        raise RuntimeError(f"No samples extracted for subject '{sub_col}' in {xlsx_path}")

    mat = np.vstack([a[:min_len] for a in channel_arrays])
    valid_mask = ~np.isnan(mat).any(axis=0)
    mat_clean = mat[:, valid_mask]
    dropped = min_len - mat_clean.shape[1]

    total_dt = time.perf_counter() - t0
    log(f"Finished {xlsx_path}: kept {mat_clean.shape[1]:,} samples (dropped {dropped:,} NaN rows) in {total_dt:.1f}s")
    return mat_clean


def cache_subject_conditions() -> list[tuple[str, np.ndarray]]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    results = []

    for cond, xlsx_path in WORKBOOKS:
        npz_path = CACHE_DIR / f"sub-{SUBJECT_COL}_{cond}.npz"
        if npz_path.exists():
            log(f"Cache hit for {cond}: loading {npz_path}")
            cached = np.load(npz_path)
            mat = cached["data"]
        else:
            mat = extract_subject_from_xlsx(xlsx_path, SUBJECT_COL, CHANNELS)
            np.savez_compressed(npz_path, data=mat, channels=np.array(CHANNELS))
            log(f"Saved cache: {npz_path}")

            if SAVE_CSV_COPY:
                csv_path = CACHE_DIR / f"sub-{SUBJECT_COL}_{cond}.csv"
                np.savetxt(csv_path, mat.T, delimiter=",", header=",".join(CHANNELS), comments="")
                log(f"Saved CSV copy: {csv_path}")

        results.append((cond, mat))

    return results


def export_to_bdf(cond_data: list[tuple[str, np.ndarray]], out_bdf: str) -> None:
    log(f"Preparing BDF export: {out_bdf}")
    cond_names = [(cond, mat.shape[1]) for cond, mat in cond_data]
    data_uv = np.ascontiguousarray(np.hstack([mat for _, mat in cond_data]), dtype=np.float64)

    if data_uv.size == 0 or not np.isfinite(data_uv).all():
        raise ValueError("Combined data is empty or contains NaN/Inf values.")

    # Auto-scale physical bounds cleanly (multiply data_uv by 1e6 if source units are Volts)
    peak = float(np.max(np.abs(data_uv)))
    phys_bound = max(32768.0, float(np.ceil(peak / 1000.0) * 1000.0))
    log(f"Shape: {data_uv.shape} | Peak |uV|: {peak:.2f} | Physical bounds: ±{phys_bound:.0f}")

    signal_headers = [
        {
            "label": ch[:16],
            "dimension": "uV",
            "sample_frequency": int(SFREQ),  # FIXED key name for pyedflib
            "physical_max": phys_bound,
            "physical_min": -phys_bound,
            "digital_max": 8388607,
            "digital_min": -8388608,
            "transducer": "",
            "prefilter": "",
        }
        for ch in CHANNELS
    ]

    with pyedflib.EdfWriter(
        out_bdf,
        n_channels=len(CHANNELS),
        file_type=pyedflib.FILETYPE_BDFPLUS,
    ) as writer:
        writer.setSignalHeaders(signal_headers)
        writer.setStartdatetime(datetime.now(timezone.utc))
        writer.writeSamples(data_uv)

        onset = 0.0
        for cond, n_samp in cond_names:
            writer.writeAnnotation(onset, -1.0, f"condition:{cond}")
            onset += n_samp / SFREQ

    size_mb = Path(out_bdf).stat().st_size / (1024 * 1024)
    log(f"Done! Wrote {out_bdf} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    t_start = time.perf_counter()
    cached_conditions = cache_subject_conditions()
    out_file = f"sternberg_sub-{SUBJECT_COL}_EO_LW_HW.bdf"
    export_to_bdf(cached_conditions, out_file)
    log(f"Total elapsed: {time.perf_counter() - t_start:.1f}s")
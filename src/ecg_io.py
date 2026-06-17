import os
from pathlib import Path
import wfdb
import matplotlib.pyplot as plt
import numpy as np

# Old Base path for the MIT-BIH Arrhythmia Database
#DATA_DIR = "/home/jovyan/my-project/physionet.org/files/mitdb/1.0.0/"

# New Base path for the MIT-BIH Arrhythmia Database
# This is to help make sure the code works both on Nautilus and VSC -Darren Kersey
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'physionet.org', 'files', 'mitdb', '1.0.0')

def load_record(record_id: str):
    """
    Loads an ECG record and its annotations.
    Returns: (signals, fields, annotations)
    """
    record_path = os.path.join(DATA_DIR, record_id)
    signals, fields = wfdb.rdsamp(record_path)
    annotations = wfdb.rdann(record_path, 'atr')
    return signals, fields, annotations

def plot_record(record_id: str, start_s: float = 0, dur_s: float = 10) -> Path:
    """
    Plots the ECG record channels with beat annotations.
    Saves a PNG to notebooks/qc/{record_id}_{start_s}s.png
    """
    signals, fields, annotations = load_record(record_id)
    fs = fields['fs']
    
    start_sample = int(start_s * fs)
    end_sample = int((start_s + dur_s) * fs)
    
    # Slice signals
    signal_slice = signals[start_sample:end_sample, :]
    time_axis = np.linspace(start_s, start_s + dur_s, signal_slice.shape[0])
    
    # Filter annotations for the window
    ann_indices = annotations.sample
    ann_symbols = np.array(annotations.symbol)
    
    mask = (ann_indices >= start_sample) & (ann_indices < end_sample)
    window_ann_indices = ann_indices[mask]
    window_ann_symbols = ann_symbols[mask]
    window_ann_times = window_ann_indices / fs
    
    n_channels = signals.shape[1]
    fig, axes = plt.subplots(n_channels, 1, figsize=(12, 4 * n_channels), sharex=True)
    if n_channels == 1:
        axes = [axes]
        
    for i in range(n_channels):
        axes[i].plot(time_axis, signal_slice[:, i], label=fields['sig_name'][i])
        
        # Overlay annotations
        # We need to find the signal value at the annotation point for better placement
        # Or just plot at a fixed height or on the signal itself.
        # Plotting on the signal:
        ann_signal_values = signal_slice[window_ann_indices - start_sample, i]
        axes[i].scatter(window_ann_times, ann_signal_values, color='red', marker='x', label='Annotations')
        
        # Add text for symbols
        for t, val, sym in zip(window_ann_times, ann_signal_values, window_ann_symbols):
            axes[i].text(t, val, sym, fontsize=12, color='darkred', fontweight='bold')
            
        axes[i].set_ylabel(f"{fields['sig_name'][i]} ({fields['units'][i]})")
        axes[i].legend(loc='upper right')
        axes[i].grid(True, linestyle='--', alpha=0.7)

    axes[-1].set_xlabel("Time (s)")
    plt.suptitle(f"Record {record_id} - {start_s}s to {start_s + dur_s}s")
    
    output_dir = Path("notebooks/qc")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{record_id}_{start_s}s.png"
    
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    
    return output_path

def get_qrs_annotations(annotations: wfdb.Annotation) -> np.ndarray:
    """
    Extracts indices of QRS complexes from ground truth annotations.
    MIT-BIH QRS symbols include: 'N', 'L', 'R', 'B', 'A', 'a', 'J', 'S', 'V', 'r', 'F', 'e', 'j', 'n', 'E', '/', 'f', 'Q', '?'
    """
    # Most common QRS labels in MIT-BIH
    qrs_symbols = {'N', 'L', 'R', 'B', 'A', 'a', 'J', 'S', 'V', 'r', 'F', 'e', 'j', 'n', 'E', '/', 'f', 'Q', '?'}
    
    indices = []
    for i, symbol in enumerate(annotations.symbol):
        if symbol in qrs_symbols:
            indices.append(annotations.sample[i])
            
    return np.array(indices)

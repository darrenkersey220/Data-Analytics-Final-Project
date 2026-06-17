import pandas as pd
import numpy as np
import os
from src.ecg_io import load_record

def extract_beats(record_id: str) -> pd.DataFrame:
    """
    Extracts beat-level features from an ECG record and saves them to a Parquet file.
    For each annotated beat:
    - Extracts a ±200 ms window (±72 samples at 360 Hz)
    - Computes RR interval to the next beat
    - Computes peak_amplitude, window_mean, window_std
    - Saves to data/features/{record_id}_beats.parquet
    """
    signals, fields, annotations = load_record(record_id)
    fs = fields['fs']
    half_window = int(0.2 * fs)  # 72 samples for 360 Hz
    
    # MIT-BIH beat symbols
    beat_symbols = {'N', 'L', 'R', 'B', 'A', 'a', 'J', 'S', 'V', 'r', 'F', 'e', 'j', 'n', 'E', '/', 'f', 'Q', '?'}
    
    # Filter for beats only and keep their original labels and indices
    beat_data = []
    for i, symbol in enumerate(annotations.symbol):
        if symbol in beat_symbols:
            beat_data.append({
                'idx': annotations.sample[i],
                'label': symbol
            })
            
    if not beat_data:
        return pd.DataFrame()
        
    indices = np.array([b['idx'] for b in beat_data])
    labels = [b['label'] for b in beat_data]
    n_beats = len(indices)
    
    # Calculate RR intervals in seconds to the next beat
    if n_beats > 1:
        rr_intervals = np.diff(indices) / fs
        rr_intervals = np.append(rr_intervals, np.nan)
        # prev_rr_interval is the interval from the previous beat to the current beat
        prev_rr_intervals = np.insert(rr_intervals[:-1], 0, np.nan)
    else:
        rr_intervals = np.array([np.nan])
        prev_rr_intervals = np.array([np.nan])

    data = []
    patient_id = record_id[:3]
    
    # Use the first channel for morphology features (usually MLII)
    signal = signals[:, 0]
    
    for i in range(n_beats):
        idx = indices[i]
        
        # Define window boundaries (±72 samples)
        start = idx - half_window
        end = idx + half_window
        
        # Skip beats where the window is out of bounds
        if start < 0 or end >= len(signal):
            continue
            
        # Extract window (inclusive of both boundaries)
        window = signal[start : end + 1]
        
        data.append({
            'record_id': record_id,
            'patient_id': patient_id,
            'beat_idx': idx,
            'rr_interval': rr_intervals[i],
            'prev_rr_interval': prev_rr_intervals[i],
            'peak_amplitude': np.max(window),
            'window_mean': np.mean(window),
            'window_std': np.std(window),
            'label': labels[i]
        })
        
    df = pd.DataFrame(data)
    
    # Drop rows with NaN values (the last beat will have a NaN rr_interval)
    df = df.dropna().reset_index(drop=True)
    
    # Save to parquet
    output_dir = "data/features"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{record_id}_beats.parquet")
    df.to_parquet(output_path)
    
    return df

import mne
import pandas as pd
import numpy as np
import os
from pathlib import Path
import yaml

def load_config(config_path):
    with open(config_path, 'r') as file:
        return yaml.safe_load(file)

def load_eeg_data(raw_dir, annotations_dir):
    """Load EEG data and annotations, assess data quality."""
    config = load_config('config/config.yaml')
    raw_files = list(Path(raw_dir).glob('*.edf'))
    data = []
    annotations = []

    for file in raw_files:
        try:
            # Load EDF file
            raw = mne.io.read_raw_edf(file, preload=True, verbose=False)
            
            # Basic data quality checks
            if raw.info['sfreq'] != config['data']['sampling_rate']:
                print(f"Warning: Sampling rate mismatch in {file.name}")
                continue
            if any(raw.info['bads']):  # Check for bad channels
                print(f"Bad channels detected in {file.name}: {raw.info['bads']}")
            
            # Load annotations (assuming text files with start/end times)
            annot_file = Path(annotations_dir) / f"{file.stem}_seizure.txt"
            if annot_file.exists():
                annot = pd.read_csv(annot_file, comment='#', names=['start', 'end', 'label'])
                annotations.append(annot)
                data.append(raw)
            else:
                print(f"No annotations found for {file.name}")
        except Exception as e:
            print(f"Error loading {file.name}: {str(e)}")

    return data, annotations

def check_data_quality(raw):
    """Assess EEG data quality (e.g., noise, missing data)."""
    # Check for missing data
    if np.any(np.isnan(raw.get_data())):
        print("Missing data detected in EEG signals.")
    
    # Check signal-to-noise ratio (basic heuristic)
    signal_power = np.var(raw.get_data())
    if signal_power < 1e-6:  # Arbitrary threshold for low power
        print("Low signal power detected, potential noise issue.")
    
    return True  # Return True if data passes quality checks

if __name__ == "__main__":
    config = load_config('config/config.yaml')
    data, annotations = load_eeg_data(config['data']['raw_dir'], config['data']['annotations_dir'])
    for raw in data:
        check_data_quality(raw)
import mne
import numpy as np
import pandas as pd
from scipy import signal
import h5py
import yaml
from pathlib import Path

def load_config(config_path):
    with open(config_path, 'r') as file:
        return yaml.safe_load(file)

def preprocess_eeg(raw, config):
    """Preprocess EEG signals: filter, segment, and extract features."""
    # Apply bandpass filter
    raw.filter(
        l_freq=config['preprocessing']['bandpass_low'],
        h_freq=config['preprocessing']['bandpass_high'],
        method='fir',
        verbose=False
    )
    
    # Apply notch filter for power line noise
    raw.notch_filter(
        freqs=config['preprocessing']['notch_freq'],
        method='fir',
        verbose=False
    )
    
    # Segment data into windows
    window_samples = int(config['preprocessing']['window_size'] * raw.info['sfreq'])
    overlap_samples = int(window_samples * config['preprocessing']['overlap'])
    
    events = mne.make_fixed_length_events(
        raw,
        id=1,
        duration=config['preprocessing']['window_size'],
        overlap=config['preprocessing']['overlap']
    )
    
    epochs = mne.Epochs(
        raw,
        events,
        tmin=0,
        tmax=config['preprocessing']['window_size'],
        baseline=None,
        preload=True,
        verbose=False
    )
    
    # Extract time-domain and frequency-domain features
    data = epochs.get_data()  # Shape: (n_epochs, n_channels, n_times)
    freqs, psd = signal.welch(data, fs=raw.info['sfreq'], axis=-1)
    
    # Example features: mean PSD, variance, and peak frequency
    features = {
        'mean_psd': np.mean(psd, axis=-1),  # Mean power spectral density
        'variance': np.var(data, axis=-1),   # Variance of time-domain signal
        'peak_freq': freqs[np.argmax(psd, axis=-1)]  # Peak frequency
    }
    
    return epochs, features

def save_preprocessed_data(epochs, features, output_path):
    """Save preprocessed data to HDF5 file."""
    with h5py.File(output_path, 'w') as f:
        f.create_dataset('epochs', data=epochs.get_data())
        for key, value in features.items():
            f.create_dataset(key, data=value)

if __name__ == "__main__":
    config = load_config('config/config.yaml')
    from data_loader import load_eeg_data
    
    data, annotations = load_eeg_data(config['data']['raw_dir'], config['data']['annotations_dir'])
    for i, raw in enumerate(data):
        epochs, features = preprocess_eeg(raw, config)
        output_file = Path(config['data']['preprocessed_dir']) / f"preprocessed_{i}.h5"
        save_preprocessed_data(epochs, features, output_file)
        print(f"Saved preprocessed data to {output_file}")
import mne
import numpy as np
import matplotlib.pyplot as plt
import yaml
from pathlib import Path

def load_config(config_path):
    """Load configuration from YAML file."""
    with open(config_path, 'r') as file:
        return yaml.safe_load(file)

def plot_eeg_signal(raw, start=0, duration=10, channels=None, save_path=None):
    """Plot EEG signals for visualization."""
    config = load_config('config/config.yaml')
    if channels is None:
        channels = raw.ch_names[:5]  # Plot first 5 channels by default
    
    times = raw.times[start:int(start + duration * config['data']['sampling_rate'])]
    data, _ = raw[channels, start:int(start + duration * config['data']['sampling_rate'])]
    
    plt.figure(figsize=(12, 6))
    for i, ch in enumerate(channels):
        plt.plot(times, data[i], label=ch)
    
    plt.xlabel('Time (s)')
    plt.ylabel('Amplitude (µV)')
    plt.title('EEG Signal')
    plt.legend()
    plt.grid(True)
    
    if save_path:
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()

def plot_psd(raw, fmin=0.5, fmax=40, save_path=None):
    """Plot power spectral density of EEG signals."""
    raw.plot_psd(fmin=fmin, fmax=fmax, show=False)
    if save_path:
        plt.savefig(save_path)
        plt.close()
    else:
        plt.show()

if __name__ == "__main__":
    config = load_config('config/config.yaml')
    raw = mne.io.read_raw_edf(Path(config['data']['raw_dir']).glob('*.edf').__next__(), preload=True)
    plot_eeg_signal(raw, save_path='eeg_signal.png')
    plot_psd(raw, save_path='psd_plot.png')
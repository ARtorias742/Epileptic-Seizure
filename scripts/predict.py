import tensorflow as tf
import numpy as np
from pathlib import Path
import yaml
from src.preprocessing.preprocess import preprocess_eeg
from src.preprocessing.data_loader import load_eeg_data

def load_config(config_path):
    """Load configuration from YAML file."""
    with open(config_path, 'r') as file:
        return yaml.safe_load(file)

def predict_seizure(model, raw, config):
    """Run inference on new EEG data."""
    # Preprocess new data
    epochs, features = preprocess_eeg(raw, config)
    X = features['mean_psd']  # Use mean PSD as input (consistent with training)
    
    # Predict
    predictions = model.predict(X)
    predictions = (predictions > 0.5).astype(int)  # Binary classification
    
    # Map predictions to time windows
    window_size = config['preprocessing']['window_size']
    overlap = config['preprocessing']['overlap']
    time_per_window = window_size * (1 - overlap)
    times = np.arange(0, len(predictions) * time_per_window, time_per_window)
    
    return times, predictions

def main():
    config = load_config('config/config.yaml')
    model = tf.keras.models.load_model('models/seizure_prediction_model.h5')
    
    # Load new EEG data (e.g., from raw directory)
    data, _ = load_eeg_data(config['data']['raw_dir'], config['data']['annotations_dir'])
    
    for raw in data:
        times, predictions = predict_seizure(model, raw, config)
        print("Predictions (0: Interictal, 1: Preictal):")
        for t, p in zip(times, predictions):
            print(f"Time {t:.2f}s: {'Preictal' if p else 'Interictal'}")

if __name__ == "__main__":
    main()
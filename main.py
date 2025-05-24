import yaml
from pathlib import Path
from src.preprocessing.data_loader import load_eeg_data
from src.preprocessing.preprocess import preprocess_eeg, save_preprocessed_data
from src.modeling.model import train_model
from src.modeling.evaluate import evaluate_model
import tensorflow as tf
import numpy as np

def load_config(config_path):
    """Load configuration from YAML file."""
    with open(config_path, 'r') as file:
        return yaml.safe_load(file)

def main():
    config = load_config('config/config.yaml')
    
    # Step 1: Load and preprocess data
    print("Loading and preprocessing EEG data...")
    data, annotations = load_eeg_data(config['data']['raw_dir'], config['data']['annotations_dir'])
    preprocessed_files = []
    for i, raw in enumerate(data):
        epochs, features = preprocess_eeg(raw, config)
        output_file = Path(config['data']['preprocessed_dir']) / f"preprocessed_{i}.h5"
        save_preprocessed_data(epochs, features, output_file)
        preprocessed_files.append(output_file)
        print(f"Saved preprocessed data to {output_file}")
    
    # Step 2: Train model
    print("Training model...")
    model, history = train_model(preprocessed_files, annotations, config)
    
    # Step 3: Evaluate model (placeholder for test data)
    print("Evaluating model...")
    # Example: Load test data (you need to prepare this)
    X_test = np.load('data/preprocessed/test_data.npy')  # Placeholder
    y_test = np.load('data/preprocessed/test_labels.npy')  # Placeholder
    evaluate_model(model, X_test, y_test)
    
    print("Pipeline completed.")

if __name__ == "__main__":
    main()
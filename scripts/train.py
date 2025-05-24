from src.preprocessing.data_loader import load_eeg_data
from src.preprocessing.preprocess import preprocess_eeg, save_preprocessed_data
from src.modeling.model import train_model
from pathlib import Path
import yaml

def main():
    config = yaml.safe_load(open('config/config.yaml', 'r'))
    
    # Load and preprocess data
    data, annotations = load_eeg_data(config['data']['raw_dir'], config['data']['annotations_dir'])
    preprocessed_files = []
    for i, raw in enumerate(data):
        epochs, features = preprocess_eeg(raw, config)
        output_file = Path(config['data']['preprocessed_dir']) / f"preprocessed_{i}.h5"
        save_preprocessed_data(epochs, features, output_file)
        preprocessed_files.append(output_file)
    
    # Train model
    model, history = train_model(preprocessed_files, annotations, config)
    print("Training completed. Model saved to models/seizure_prediction_model.h5")

if __name__ == "__main__":
    main()
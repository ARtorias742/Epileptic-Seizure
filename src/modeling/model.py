import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
import numpy as np
import h5py
import yaml
from sklearn.model_selection import train_test_split

def load_config(config_path):
    with open(config_path, 'r') as file:
        return yaml.safe_load(file)

def load_preprocessed_data(file_path):
    """Load preprocessed EEG data and features."""
    with h5py.File(file_path, 'r') as f:
        epochs = f['epochs'][:]
        features = {key: f[key][:] for key in f.keys() if key != 'epochs'}
    return epochs, features

def build_model(input_shape, config):
    """Build LSTM model for seizure prediction."""
    model = Sequential([
        LSTM(config['model']['lstm_units'], input_shape=input_shape, return_sequences=False),
        Dropout(config['model']['dropout']),
        Dense(32, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=config['model']['learning_rate']),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    return model

def train_model(data_files, annotations, config):
    """Train the model on preprocessed EEG data."""
    X, y = [], []
    
    for file, annot in zip(data_files, annotations):
        epochs, features = load_preprocessed_data(file)
        # Example: Use mean_psd as input feature
        X.append(features['mean_psd'])
        # Label windows based on annotations (1 for preictal, 0 for interictal)
        labels = np.zeros(epochs.shape[0])
        for _, row in annot.iterrows():
            start_idx = int(row['start'] * config['data']['sampling_rate'] / 
                          (config['preprocessing']['window_size'] * (1 - config['preprocessing']['overlap'])))
            end_idx = int(row['end'] * config['data']['sampling_rate'] / 
                         (config['preprocessing']['window_size'] * (1 - config['preprocessing']['overlap'])))
            labels[start_idx:end_idx] = 1
        y.append(labels)
    
    X = np.concatenate(X, axis=0)
    y = np.concatenate(y, axis=0)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Build and train model
    model = build_model(input_shape=(X_train.shape[1], X_train.shape[2]), config=config)
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=config['model']['epochs'],
        batch_size=config['model']['batch_size'],
        verbose=1
    )
    
    model.save('models/seizure_prediction_model.h5')
    return model, history

if __name__ == "__main__":
    config = load_config('config/config.yaml')
    from data_loader import load_eeg_data
    
    data, annotations = load_eeg_data(config['data']['raw_dir'], config['data']['annotations_dir'])
    preprocessed_files = list(Path(config['data']['preprocessed_dir']).glob('*.h5'))
    model, history = train_model(preprocessed_files, annotations, config)
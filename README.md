### Epileptic Seizure Prediction Using EEG Data

This project develops a machine learning model to predict epileptic seizures using EEG signals from the CHB-MIT Scalp EEG Database. It uses MNE-Python for preprocessing and TensorFlow for deep learning to identify pre-seizure patterns.

## Setup

1. Install dependencies:
    ```
    pip install -r requirements.txt
    ```

2. Download the CHB-MIT dataset from PhysioNet and place .edf files in data/raw/ and annotations in data/annotations/.

3. Configure parameters in config/config.yaml.

## Usage

Run the training pipeline:

    ```
    python scripts/train.py
    ```

Explore data in notebooks/explore_data.ipynb.

### Directory Structure

* `data/`: Raw and preprocessed EEG data, annotations.
* `src/`: Source code for preprocessing, modeling, and utilities.
* `notebooks/`: Jupyter notebooks for data exploration.
* `config/`: Configuration files.
* `scripts/`: Scripts for training and inference.

### Notes

* Ensure sufficient RAM (16GB+) and GPU for training.
* Annotations should be in `.txt` or `.csv` format with start/end times and labels.


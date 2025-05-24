import tensorflow as tf
import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score, classification_report
import matplotlib.pyplot as plt

def evaluate_model(model, X_test, y_test):
    """Evaluate the model and plot results."""
    y_pred = (model.predict(X_test) > 0.5).astype(int)
    print("Classification Report:")
    print(classification_report(y_test, y_pred))
    
    print(f"ROC AUC Score: {roc_auc_score(y_test, y_pred)}")
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 4))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.colorbar()
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig('confusion_matrix.png')
    plt.close()

if __name__ == "__main__":
    model = tf.keras.models.load_model('models/seizure_prediction_model.h5')
    # Load test data (example)
    X_test = np.load('data/preprocessed/test_data.npy')  # Placeholder
    y_test = np.load('data/preprocessed/test_labels.npy')  # Placeholder
    evaluate_model(model, X_test, y_test)
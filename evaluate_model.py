import os
import pickle
import time
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    roc_curve,
    auc,
)
from sklearn.preprocessing import label_binarize

# Configuration
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
DATASET_TEST = os.path.join('dataset', 'Testing')
MODEL_DIR = 'models'
RESULTS_DIR = 'training_results'
STATIC_RESULTS = os.path.join('static', 'results')

os.makedirs(STATIC_RESULTS, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


def load_test_dataset():
    test_ds = tf.keras.utils.image_dataset_from_directory(
        DATASET_TEST,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )
    class_names = test_ds.class_names

    images, labels = [], []
    for img_batch, lbl_batch in test_ds:
        images.append(img_batch.numpy())
        labels.append(lbl_batch.numpy())

    X_test = np.vstack(images)
    y_test = np.concatenate(labels)
    return X_test, y_test, class_names


def prepare_model_input(X_test, model_key):
    if model_key == 'mobilenetv2':
        return tf.keras.applications.mobilenet_v2.preprocess_input(X_test.astype(np.float32))
    return X_test.astype(np.float32)


def plot_training_curves(histories, output_dir):
    paths = {}
    if not isinstance(histories, dict):
        return paths

    for model_key in ['cnn', 'cnn_lstm', 'mobilenetv2']:
        hist = histories.get(model_key)
        if not hist:
            continue

        acc = hist.get('accuracy', [])
        val_acc = hist.get('val_accuracy', [])
        loss = hist.get('loss', [])
        val_loss = hist.get('val_loss', [])
        epochs = range(1, len(acc) + 1)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

        ax1.plot(epochs, acc, label='Train Accuracy')
        if val_acc:
            ax1.plot(epochs, val_acc, label='Val Accuracy')
        ax1.set_title(f'{model_key.upper()} Accuracy')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        ax2.plot(epochs, loss, label='Train Loss')
        if val_loss:
            ax2.plot(epochs, val_loss, label='Val Loss')
        ax2.set_title(f'{model_key.upper()} Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        save_path = os.path.join(output_dir, f'curves_{model_key}.png').replace('\\', '/')
        plt.savefig(save_path)
        plt.close()
        paths[model_key] = save_path

    return paths


def plot_confusion_matrix(cm, class_names, model_key):
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title(f'Confusion Matrix - {model_key.upper()}')
    plt.colorbar()

    ticks = np.arange(len(class_names))
    plt.xticks(ticks, class_names, rotation=35, ha='right')
    plt.yticks(ticks, class_names)

    thresh = cm.max() / 2.0 if cm.size > 0 else 0
    for i, j in np.ndindex(cm.shape):
        plt.text(
            j,
            i,
            format(cm[i, j], 'd'),
            horizontalalignment='center',
            color='white' if cm[i, j] > thresh else 'black',
        )

    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()

    out_path = os.path.join(STATIC_RESULTS, f'confusion_matrix_{model_key}.png').replace('\\', '/')
    plt.savefig(out_path)
    plt.close()
    return out_path


def plot_per_class_metrics(y_test, y_pred, class_names, model_key):
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, labels=list(range(len(class_names))), average=None, zero_division=0
    )

    x = np.arange(len(class_names))
    width = 0.25

    plt.figure(figsize=(8, 4.5))
    plt.bar(x - width, prec, width, label='Precision')
    plt.bar(x, rec, width, label='Recall')
    plt.bar(x + width, f1, width, label='F1-Score')

    plt.xticks(x, class_names, rotation=25, ha='right')
    plt.ylim(0, 1.05)
    plt.ylabel('Score')
    plt.title(f'Per-Class Precision, Recall & F1 - {model_key.upper()}')
    plt.legend()
    plt.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()

    out_path = os.path.join(STATIC_RESULTS, f'per_class_prf_{model_key}.png').replace('\\', '/')
    plt.savefig(out_path)
    plt.close()
    return out_path


def plot_roc_curves(y_test, preds, class_names, model_key):
    num_classes = len(class_names)
    y_bin = label_binarize(y_test, classes=list(range(num_classes)))

    plt.figure(figsize=(7, 5))
    for i in range(num_classes):
        if np.sum(y_bin[:, i]) == 0:
            continue
        fpr, tpr, _ = roc_curve(y_bin[:, i], preds[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f'{class_names[i]} (AUC = {roc_auc:.2f})')

    plt.plot([0, 1], [0, 1], 'k--', alpha=0.5)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'Multi-Class ROC Curve - {model_key.upper()}')
    plt.legend(loc='lower right', fontsize=8)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    out_path = os.path.join(STATIC_RESULTS, f'roc_curve_{model_key}.png').replace('\\', '/')
    plt.savefig(out_path)
    plt.close()
    return out_path


def plot_class_probability_bar(preds, class_names, model_key):
    mean_probs = np.mean(preds, axis=0) * 100.0
    y_pos = np.arange(len(class_names))

    plt.figure(figsize=(7, 4))
    plt.barh(y_pos, mean_probs, color='#4f46e5')
    plt.yticks(y_pos, class_names)
    plt.xlabel('Mean Predicted Probability (%)')
    plt.title(f'Mean Class Probability Distribution - {model_key.upper()}')
    plt.xlim(0, 100)
    plt.gca().invert_yaxis()
    plt.grid(True, axis='x', alpha=0.3)
    plt.tight_layout()

    out_path = os.path.join(STATIC_RESULTS, f'class_prob_bar_{model_key}.png').replace('\\', '/')
    plt.savefig(out_path)
    plt.close()
    return out_path


def plot_slice_profile(X_test, model_key):
    slice_means = np.mean(X_test, axis=(1, 2, 3))
    indices = np.arange(1, len(slice_means) + 1)

    plt.figure(figsize=(8, 3.8))
    plt.plot(indices, slice_means, linewidth=1.2, color='#0284c7')
    plt.title(f'Test Scan Intensity Profile - {model_key.upper()}')
    plt.xlabel('Test Scan Index')
    plt.ylabel('Mean Pixel Intensity')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    out_path = os.path.join(STATIC_RESULTS, f'slice_profile_{model_key}.png').replace('\\', '/')
    plt.savefig(out_path)
    plt.close()
    return out_path


def plot_success_failure_grid(X_test, y_test, y_pred, class_names, model_key):
    correct_idx = np.where(y_pred == y_test)[0]
    incorrect_idx = np.where(y_pred != y_test)[0]

    samples, titles = [], []
    for idx in correct_idx[:3]:
        img = X_test[idx] / 255.0 if np.max(X_test[idx]) > 1 else X_test[idx]
        samples.append(np.clip(img, 0, 1))
        titles.append(f'OK: {class_names[y_pred[idx]]}')

    for idx in incorrect_idx[:3]:
        img = X_test[idx] / 255.0 if np.max(X_test[idx]) > 1 else X_test[idx]
        samples.append(np.clip(img, 0, 1))
        titles.append(f'Pred {class_names[y_pred[idx]]}\nTrue {class_names[y_test[idx]]}')

    if not samples:
        return None

    cols = len(samples)
    fig, axes = plt.subplots(1, cols, figsize=(2.6 * cols, 3.2))
    if cols == 1:
        axes = [axes]

    for ax, img, title in zip(axes, samples, titles):
        ax.imshow(img)
        ax.set_title(title, fontsize=8)
        ax.axis('off')

    plt.tight_layout()
    out_path = os.path.join(STATIC_RESULTS, f'sample_grid_{model_key}.png').replace('\\', '/')
    plt.savefig(out_path)
    plt.close()
    return out_path


def main():
    X_test, y_test, class_names = load_test_dataset()

    histories = {}
    hist_path = os.path.join(RESULTS_DIR, 'training_histories.pkl')
    if os.path.exists(hist_path):
        with open(hist_path, 'rb') as f:
            histories = pickle.load(f)

    curve_paths = plot_training_curves(histories, STATIC_RESULTS)

    models_to_evaluate = {
        'cnn': os.path.join(MODEL_DIR, 'brain_tumor_cnn.keras'),
        'cnn_lstm': os.path.join(MODEL_DIR, 'brain_tumor_cnn_lstm.keras'),
        'mobilenetv2': os.path.join(MODEL_DIR, 'brain_tumor_mobilenetv2.keras'),
    }

    evaluation_results = {}

    for key, path in models_to_evaluate.items():
        if not os.path.exists(path):
            print(f'[WARNING] Missing model: {path}')
            continue

        print(f'[INFO] Evaluating {key.upper()}...')
        model = tf.keras.models.load_model(path)
        size_mb = os.path.getsize(path) / (1024 * 1024)

        model_input = prepare_model_input(X_test, key)
        start = time.time()
        preds = model.predict(model_input, batch_size=BATCH_SIZE, verbose=0)
        elapsed = time.time() - start

        y_pred = np.argmax(preds, axis=1)
        acc = accuracy_score(y_test, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, y_pred, average='weighted', zero_division=0
        )
        cm = confusion_matrix(y_test, y_pred)

        evaluation_results[key] = {
            'accuracy': float(acc),
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1),
            'model_size_mb': float(size_mb),
            'inference_time_sec': float(elapsed),
            'confusion_matrix': cm.tolist(),
            'confusion_matrix_path': plot_confusion_matrix(cm, class_names, key),
            'per_class_prf_path': plot_per_class_metrics(y_test, y_pred, class_names, key),
            'roc_curve_path': plot_roc_curves(y_test, preds, class_names, key),
            'class_prob_bar_path': plot_class_probability_bar(preds, class_names, key),
            'slice_profile_path': plot_slice_profile(X_test, key),
            'sample_grid_path': plot_success_failure_grid(X_test, y_test, y_pred, class_names, key),
            'curves_path': curve_paths.get(key),
        }

        print(f' -> Acc: {acc:.4f} | F1: {f1:.4f} | Size: {size_mb:.2f} MB | Time: {elapsed:.2f}s')

    out_pkl = os.path.join(RESULTS_DIR, 'evaluation_metrics.pkl')
    with open(out_pkl, 'wb') as f:
        pickle.dump(evaluation_results, f)

    print(f'[SUCCESS] Saved metrics to {out_pkl}')


if __name__ == '__main__':
    main()
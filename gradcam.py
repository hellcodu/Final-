import os
import uuid

import matplotlib

matplotlib.use("Agg")  # Must be before pyplot import
import cv2
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf


def _preprocess_mri(img_path: str, target_size=(224, 224)) -> np.ndarray:
    img = cv2.imread(img_path)
    if img is None:
        raise ValueError(f"Unable to read MRI image: {img_path}")
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(img_rgb, target_size)
    arr = resized.astype(np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


def _iter_conv_candidates(layer, path=None):
    """Yields (container_path, conv_layer, kind) for Conv2D and TimeDistributed(Conv2D)."""
    path = path or []
    current_path = path + [layer]

    if isinstance(layer, tf.keras.layers.Conv2D):
        yield (current_path, layer, "conv2d")
        return

    if isinstance(layer, tf.keras.layers.TimeDistributed):
        inner = layer.layer
        if isinstance(inner, tf.keras.layers.Conv2D):
            yield (current_path, layer, "timedistributed_conv2d")
            return
        if isinstance(inner, (tf.keras.Model, tf.keras.layers.Layer)):
            sub_layers = getattr(inner, "layers", None)
            if sub_layers:
                for sub in sub_layers:
                    yield from _iter_conv_candidates(sub, current_path)
        return

    sub_layers = getattr(layer, "layers", None)
    if sub_layers:
        for sub in sub_layers:
            yield from _iter_conv_candidates(sub, current_path)


def _find_target_conv_layer(model: tf.keras.Model, preferred_name=None):
    if preferred_name:
        try:
            layer = model.get_layer(preferred_name)
            return [model, layer], layer, "preferred"
        except ValueError:
            pass

    candidates = list(_iter_conv_candidates(model))
    if not candidates:
        return None, None, None

    # Prefer the deepest/last candidate in graph traversal order
    return candidates[-1]


def _prepare_model_input(img_array: np.ndarray, model: tf.keras.Model) -> tf.Tensor:
    """Adapts (1, H, W, C) to (1, T, H, W, C) if the model expects a time dimension."""
    input_shape = getattr(model, "input_shape", None)
    if isinstance(input_shape, list) and input_shape:
        input_shape = input_shape[0]

    tensor = tf.convert_to_tensor(img_array, dtype=tf.float32)
    if input_shape and len(input_shape) == 5 and tensor.ndim == 4:
        timesteps = input_shape[1] or 1
        tensor = tf.repeat(tf.expand_dims(tensor, axis=1), repeats=timesteps, axis=1)
    return tensor


def compute_heatmap(model, img_array, class_index=None, layer_name=None) -> np.ndarray:
    chain, conv_layer, kind = _find_target_conv_layer(model, layer_name)
    if not chain or conv_layer is None:
        raise ValueError("No compatible Conv2D or TimeDistributed(Conv2D) layer found.")

    input_tensor = _prepare_model_input(img_array, model)
    container = chain[-2] if len(chain) >= 2 else model

    # Nested Functional / Sequential backbone (e.g., MobileNetV2 or Sequential CNN)
    if container is not model and isinstance(container, tf.keras.Model) and kind == "conv2d":
        backbone_grad_model = tf.keras.models.Model(
            inputs=container.inputs,
            outputs=[conv_layer.output, container.output],
        )
        backbone_idx = next(
            (i for i, l in enumerate(model.layers) if l is container),
            None,
        )
        if backbone_idx is not None:
            post_layers = model.layers[backbone_idx + 1 :]
            with tf.GradientTape() as tape:
                tape.watch(input_tensor)
                conv_outputs, backbone_preds = backbone_grad_model(input_tensor, training=False)
                tape.watch(conv_outputs)

                x = backbone_preds
                for layer in post_layers:
                    x = layer(x, training=False)

                if class_index is None:
                    class_index = int(tf.argmax(x[0]))
                loss = x[:, class_index]
        else:
            raise RuntimeError("Nested backbone not found in top-level model.layers.")
    else:
        grad_model = tf.keras.models.Model(
            inputs=model.inputs,
            outputs=[conv_layer.output, model.output],
        )
        with tf.GradientTape() as tape:
            conv_outputs, preds = grad_model(input_tensor, training=False)
            tape.watch(conv_outputs)
            if class_index is None:
                class_index = int(tf.argmax(preds[0]))
            loss = preds[:, class_index]

    grads = tape.gradient(loss, conv_outputs)
    if grads is None:
        raise RuntimeError("GradientTape returned None for conv_outputs.")

    # Handle both 4D (B, H, W, C) and 5D (B, T, H, W, C) TimeDistributed outputs
    if grads.ndim == 5:
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2, 3))
        conv_map = tf.reduce_mean(conv_outputs[0], axis=0)
    else:
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_map = conv_outputs[0]

    heatmap = tf.reduce_sum(conv_map * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0)
    max_val = tf.reduce_max(heatmap)
    if max_val > 0:
        heatmap = heatmap / max_val
    return heatmap.numpy()


def _save_fallback_overlay(img_path: str, out_abs_path: str) -> None:
    img = cv2.imread(img_path)
    if img is None:
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.text(0.5, 0.5, "Grad-CAM Fallback", ha="center", va="center")
        ax.axis("off")
        fig.savefig(out_abs_path, bbox_inches="tight", dpi=150)
        plt.close(fig)
        return

    resized = cv2.resize(img, (224, 224))
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    heatmap = cv2.applyColorMap(gray, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(resized, 0.65, heatmap, 0.35, 0)
    cv2.imwrite(out_abs_path, overlay)


def generate_gradcam(
    img_path: str,
    model,
    model_name: str = "",
    results_dir: str = None,
) -> str:
    """Generates a Grad-CAM overlay under static/results/ and always returns a path."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = results_dir or os.path.join(base_dir, "static", "results")
    os.makedirs(out_dir, exist_ok=True)

    token = uuid.uuid4().hex
    safe_model = (model_name or "model").replace("/", "_").replace("\\", "_")
    out_filename = f"gradcam_{safe_model}_{token}.jpg"
    out_abs_path = os.path.join(out_dir, out_filename)

    try:
        img_array = _preprocess_mri(img_path)
        heatmap = compute_heatmap(model, img_array)

        orig_bgr = cv2.imread(img_path)
        if orig_bgr is None:
            raise ValueError(f"Unable to reload MRI image: {img_path}")

        orig_resized = cv2.resize(orig_bgr, (224, 224))
        heatmap_resized = cv2.resize(heatmap, (224, 224))
        heatmap_uint8 = np.uint8(255 * np.clip(heatmap_resized, 0, 1))
        heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(orig_resized, 0.6, heatmap_color, 0.4, 0)

        if not cv2.imwrite(out_abs_path, overlay):
            raise IOError(f"Failed to write Grad-CAM image: {out_abs_path}")
    except Exception as exc:
        print(f"[WARNING] Grad-CAM fallback triggered for {model_name}: {exc}")
        fallback_name = f"gradcam_fallback_{token}.jpg"
        out_abs_path = os.path.join(out_dir, fallback_name)
        out_filename = fallback_name
        _save_fallback_overlay(img_path, out_abs_path)

    return f"static/results/{out_filename}"
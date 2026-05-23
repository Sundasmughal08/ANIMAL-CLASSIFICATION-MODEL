import gradio as gr
import numpy as np
import tensorflow as tf
from PIL import Image

# Model load karein
model = tf.keras.models.load_model("animals_model.keras")

# Class names (alphabetical order — same as training)
CLASS_NAMES = ['butterfly', 'cat', 'chicken', 'cow', 'dog',
               'elephant', 'horse', 'sheep', 'spider', 'squirrel']

# Animal emojis
EMOJIS = {
    'butterfly': '🦋',
    'cat': '🐱',
    'chicken': '🐔',
    'cow': '🐄',
    'dog': '🐶',
    'elephant': '🐘',
    'horse': '🐴',
    'sheep': '🐑',
    'spider': '🕷️',
    'squirrel': '🐿️'
}

def predict_animal(image):
    if image is None:
        return "Please upload an image!"

    # Image preprocess
    img = Image.fromarray(image).resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Prediction
    predictions = model.predict(img_array, verbose=0)[0]
    top3_idx = np.argsort(predictions)[::-1][:3]

    result = "### 🔍 Results:\n\n"
    for i, idx in enumerate(top3_idx):
        animal = CLASS_NAMES[idx]
        emoji = EMOJIS[animal]
        prob = predictions[idx] * 100
        bar = "█" * int(prob / 5) + "░" * (20 - int(prob / 5))
        result += f"**{i+1}. {emoji} {animal.capitalize()}** — {prob:.1f}%\n"
        result += f"`{bar}`\n\n"

    return result


# Gradio Interface
with gr.Blocks(title="Animal Classifier") as demo:
    gr.Markdown("# 🐾 Animal Image Classifier")
    gr.Markdown("10 animals classify kar sakta hai: Butterfly, Cat, Chicken, Cow, Dog, Elephant, Horse, Sheep, Spider, Squirrel")

    with gr.Row():
        with gr.Column():
            image_input = gr.Image(label="Animal ki Photo Upload Karein", type="numpy")
            classify_btn = gr.Button("🔍 Classify Animal", variant="primary")
        with gr.Column():
            output = gr.Markdown(label="Result")

    classify_btn.click(
        fn=predict_animal,
        inputs=image_input,
        outputs=output
    )

demo.launch()

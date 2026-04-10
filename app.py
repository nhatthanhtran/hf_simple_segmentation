from ultralytics import YOLO
import gradio as gr
from PIL import Image
import numpy as np

# Load model
model = YOLO("yolov8n-seg.pt")
# model = YOLO("model.pt")

def predict(image):
    results = model(image)
    annotated = results[0].plot()  # draw boxes
    return annotated

demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil"),
    outputs=gr.Image(type="numpy"),
    title="YOLO Detection Demo"
)

demo.launch()
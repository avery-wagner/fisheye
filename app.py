import gradio as gr
from ultralytics import YOLO
import numpy as np

_model = YOLO("fisheye_best.pt")

CLASS_INFO = {
    0: (
        "Surgeonfish",
        "Acanthurus nigrofuscus",
        "Brown surgeonfish — a dominant reef grazer in Indo-Pacific reefs, "
        "ecologically analogous to Caribbean surgeonfish studied by the GIL Lab.",
    ),
    1: (
        "Parrotfish",
        "Scaridae spp.",
        "Parrotfish — critical reef herbivores that scrape algae and bioerod "
        "coral, producing the fine sand found on reef beaches.",
    ),
    2: (
        "Rabbitfish",
        "Siganus fuscescens",
        "Mottled spinefoot — a schooling herbivore that grazes algae "
        "from reef flats and rubble zones.",
    ),
    3: (
        "Surgeonfish",
        "Zebrasoma scopas",
        "Twospine surgeonfish — an active roving herbivore that defends "
        "algal feeding territories on coral reef slopes.",
    ),
}


def predict(image: np.ndarray):
    if image is None:
        return None, "Upload a fish image to get started."
    results = _model.predict(source=image, imgsz=416, conf=0.20, verbose=False)[0]
    annotated = results.plot()
    if len(results.boxes) == 0:
        return (
            annotated,
            "**No herbivore detected**. Please try a clearer or closer image.",
        )
    best = int(results.boxes.conf.argmax().item())
    cls = int(results.boxes.cls[best].item())
    conf = float(results.boxes.conf[best].item())
    group, species, blurb = CLASS_INFO.get(cls, ("Unknown", "Unknown", ""))
    label = (
        f"### {group}\n" f"*{species}*\n\n" f"**Confidence:** {conf:.1%}\n\n" f"{blurb}"
    )
    return annotated, label


demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="numpy", label="Fish image"),
    outputs=[
        gr.Image(label="Detection"),
        gr.Markdown(label="Species"),
    ],
    title="FISHEYE — Roving Herbivore Detector",
    description=(
        "Fine-tuned YOLOv8n classifying coral reef roving herbivores "
        "(surgeonfish, parrotfish, rabbitfish) from Fish4Knowledge dataset.\n"
        "Upload a cropped fish image to identify the species."
    ),
    theme=gr.themes.Ocean(),
    allow_flagging="never",
)

if __name__ == "__main__":
    demo.launch()

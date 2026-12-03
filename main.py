import gradio as gr
from fastai.vision.all import load_learner

learn = load_learner("models/model.pkl")

categories = ("bengin","malignant","normal")

def classify_image(img):
    pred, idx, probs = learn.predict(img)
    return {
        category: float(prob)
        for category, prob in zip(categories, probs)
    }

image = gr.Image(type="pil", image_mode="RGB", width=192, height=192)
label = gr.Label()

intf = gr.Interface(fn=classify_image, inputs=image, outputs=label)
intf.launch(share=True)


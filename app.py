import streamlit as st
import torch
import timm
import torch.nn as nn
import cv2
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
import torch.nn.functional as F

# Load model

@st.cache_resource
def load_model():
    model = timm.create_model('swin_tiny_patch4_window7_224', pretrained=False)
    model.head = nn.Linear(768, 2)

    model.load_state_dict(torch.load("final_swin_deepfake.pth", map_location="cpu"))
    model.eval()
    return model

model = load_model()


# Transform

transform = A.Compose([
    A.Resize(224, 224),
    A.Normalize(),
    ToTensorV2()
])


# Prediction function

def predict(image):
    image = transform(image=image)['image']
    image = image.unsqueeze(0)

    with torch.no_grad():
        output = model(image)

        # If you kept your old training (with mean)
        output = output.mean(dim=[1, 2])

        probs = F.softmax(output, dim=1)

    real_prob = probs[0][0].item() * 100
    fake_prob = probs[0][1].item() * 100

    pred = 0 if real_prob > fake_prob else 1
    label = "REAL" if pred == 0 else "FAKE"

    return label, real_prob, fake_prob


st.title("Deepfake Detection App")
st.write("Upload a face image to check if it's REAL or FAKE")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # Convert uploaded file to image
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, 1)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Show image
    st.image(image_rgb, caption="Uploaded Image", width=400)

    # Predict
    result, real_prob, fake_prob = predict(image_rgb)

    # Show result
    if result == "REAL":
        st.success(f"REAL")
    else:
        st.error(f"FAKE")
    # st.subheader("Prediction Confidence")

    # st.write(f"**Real:** {real_prob:.2f}%")
    # st.write(f"**Fake:** {fake_prob:.2f}%")
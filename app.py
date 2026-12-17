import streamlit as st
import numpy as np, os, gdown
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image as img_pre

st.title("PLANT DISEASE DETECTOR")
st.write("Using CNN + PlantVillage Dataset | 15 Classes | 88.65% Validation Accuracy")

# Model Download from drive 
file_id = "1gjj593H0g190L10tHXwsjY-2VNgJ_Sgx"
url = f"https://drive.google.com/uc?id={file_id}"
if not os.path.exists("plant_model.h5"):
    gdown.download(url, "plant_model.h5", quiet=False)

model = load_model("plant_model.h5")

classes = ['Pepper__bell___Bacterial_spot', 'Potato___healthy', 'Tomato_Leaf_Mold', 'Tomato__Tomato_YellowLeaf__Curl_Virus', 'Tomato_Bacterial_spot', 'Tomato_Septoria_leaf_spot', 'Tomato_healthy', 'Tomato_Spider_mites_Two_spotted_spider_mite', 'Tomato_Early_blight', 'Tomato__Target_Spot', 'Pepper__bell___healthy', 'Potato___Late_blight', 'Tomato_Late_blight', 'Potato___Early_blight', 'Tomato__Tomato_mosaic_virus']

uploaded = st.file_uploader("Photo choose karo", type=["jpg", "png", "jpeg"])
if uploaded:
    img = Image.open(uploaded)
    st.image(img, caption="Uploaded Image", width=300)
    if st.button("Predict"):
        x = img_pre.img_to_array(img.resize((128, 128))) / 255.0
        pred = classes[np.argmax(model.predict(np.array([x])))]
        st.success(f"Predicted Disease: {pred}")
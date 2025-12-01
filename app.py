# import os
# import streamlit as st
# from tensorflow import keras
# import numpy as np
# from PIL import Image
# import matplotlib.pyplot as plt
# import matplotlib as mpl
# import tensorflow as tf
# import requests
# from io import BytesIO

# #Streamlit Page Config 
# st.set_page_config(page_title="Brain Tumor Classifier", layout="wide")

# # Load Model 
# @st.cache_resource
# def load_model():
#     model = keras.models.load_model("brain_tumor_model.h5")
#     return model

# Model_1 = load_model()
# last_conv_layer_name = "Top_Conv_Layer"
# class_names = ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary']

# #  Helper Functions 
# def get_img_array(img, size=(224, 224)):
#     if isinstance(img, str):
#         img = Image.open(img)
#     # Ensure the image has 3 channels
#     img = img.convert("RGB")
#     img = img.resize(size)
#     array = np.array(img)
#     array = np.expand_dims(array, axis=0)
#     return array

# def make_gradcam_heatmap(img_array, model=Model_1, last_conv_layer_name=last_conv_layer_name, pred_index=None):
#     grad_model = keras.models.Model(
#         model.inputs, [model.get_layer(last_conv_layer_name).output, model.output]
#     )
#     with tf.GradientTape() as tape:
#         last_conv_layer_output, preds = grad_model(img_array)
#         preds = tf.squeeze(preds)  # Make preds 1D
#         if pred_index is None:
#             pred_index = tf.argmax(preds)
#         class_channel = preds[pred_index]  # Correct indexing for 1D
#     grads = tape.gradient(class_channel, last_conv_layer_output)
#     pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
#     last_conv_layer_output = last_conv_layer_output[0]
#     heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
#     heatmap = tf.squeeze(heatmap)
#     heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
#     return heatmap.numpy()

# def superimpose_heatmap(img, heatmap, alpha=0.4):
#     # Ensure img is RGB
#     if img.mode != "RGB":
#         img = img.convert("RGB")
#     img = np.array(img)
    
#     heatmap = np.uint8(255 * heatmap)
#     jet = mpl.colormaps["jet"]
#     jet_colors = jet(np.arange(256))[:, :3]
#     jet_heatmap = jet_colors[heatmap]
#     jet_heatmap = keras.utils.array_to_img(jet_heatmap).resize((img.shape[1], img.shape[0]))
#     jet_heatmap = np.array(jet_heatmap)
    
#     superimposed_img = jet_heatmap * alpha + img
#     superimposed_img = np.uint8(superimposed_img)
#     return Image.fromarray(superimposed_img)

# def predict_and_visualize(img):
#     img_array = get_img_array(img)
#     preds = Model_1.predict(img_array)[0]
#     pred_idx = np.argmax(preds)
#     pred_label = class_names[pred_idx]
#     confidence = preds[pred_idx] * 100
#     heatmap = make_gradcam_heatmap(img_array)
#     gradcam_img = superimpose_heatmap(img, heatmap)
#     return pred_label, confidence, preds, gradcam_img

# # ---------------- Streamlit UI ----------------
# st.title("🧠 Brain Tumor MRI Classification with Grad-CAM")

# st.write("Upload an MRI image or provide an image URL")

# # Option 1: Upload local file
# uploaded_file = st.file_uploader("Upload an MRI Image", type=["jpg", "jpeg", "png"])

# # Option 2: Enter image URL
# image_url = st.text_input("Or enter an image URL:")

# img = None
# if uploaded_file:
#     img = Image.open(uploaded_file).convert("RGB")
# elif image_url:
#     try:
#         response = requests.get(image_url)
#         img = Image.open(BytesIO(response.content)).convert("RGB")
#     except:
#         st.error("Unable to load image from the URL.")

# if img is not None:
#     # Display uploaded/fetched image
#     st.image(img, caption="Input MRI Image", width=400, use_container_width=False)

#     if st.button("Classify Image"):
#         with st.spinner("Classifying..."):
#             pred_label, confidence, preds, gradcam_img = predict_and_visualize(img)

#         st.success(f"Predicted Class: {pred_label} ({confidence:.2f}%)")

#         # Display Grad-CAM overlay
#         st.image(gradcam_img, caption="Grad-CAM Heatmap Overlay", width=400, use_container_width=False)

#         # Prediction Probabilities
#         st.subheader("Prediction Probabilities")
#         for label, prob in zip(class_names, preds):
#             st.write(f"{label}: {prob * 100:.0f}%")












import os
import streamlit as st
from tensorflow import keras
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib as mpl
import tensorflow as tf
import requests
from io import BytesIO

#Streamlit Page Config 
st.set_page_config(page_title="Brain Tumor Classifier", layout="wide")

# Load Model 
@st.cache_resource
def load_model():
    model = keras.models.load_model("brain_tumor_model.h5")
    return model

Model_1 = load_model()
last_conv_layer_name = "Top_Conv_Layer"
class_names = ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary']

#  Helper Functions 
def get_img_array(img, size=(224, 224)):
    if isinstance(img, str):
        img = Image.open(img)
    # Ensure the image has 3 channels
    img = img.convert("RGB")
    img = img.resize(size)
    array = np.array(img)
    array = np.expand_dims(array, axis=0)
    return array

def make_gradcam_heatmap(img_array, model=Model_1, last_conv_layer_name=last_conv_layer_name, pred_index=None):
    grad_model = keras.models.Model(
        model.inputs, [model.get_layer(last_conv_layer_name).output, model.output]
    )
    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model(img_array)
        preds = tf.squeeze(preds)  # Make preds 1D
        if pred_index is None:
            pred_index = tf.argmax(preds)
        class_channel = preds[pred_index]  # Correct indexing for 1D
    grads = tape.gradient(class_channel, last_conv_layer_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    last_conv_layer_output = last_conv_layer_output[0]
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy()

def superimpose_heatmap(img, heatmap, alpha=0.4):
    # Ensure img is RGB
    if img.mode != "RGB":
        img = img.convert("RGB")
    img = np.array(img)
    
    heatmap = np.uint8(255 * heatmap)
    jet = mpl.colormaps["jet"]
    jet_colors = jet(np.arange(256))[:, :3]
    jet_heatmap = jet_colors[heatmap]
    jet_heatmap = keras.utils.array_to_img(jet_heatmap).resize((img.shape[1], img.shape[0]))
    jet_heatmap = np.array(jet_heatmap)
    
    superimposed_img = jet_heatmap * alpha + img
    superimposed_img = np.uint8(superimposed_img)
    return Image.fromarray(superimposed_img)

def predict_and_visualize(img):
    img_array = get_img_array(img)
    preds = Model_1.predict(img_array)[0]
    pred_idx = np.argmax(preds)
    pred_label = class_names[pred_idx]
    confidence = preds[pred_idx] * 100
    heatmap = make_gradcam_heatmap(img_array)
    gradcam_img = superimpose_heatmap(img, heatmap)
    return pred_label, confidence, preds, gradcam_img

# ---------------- Streamlit UI ----------------
st.title("🧠 Brain Tumor MRI Classification with Grad-CAM")

st.write("Upload an MRI image or provide an image URL")

# Option 1: Upload local file
uploaded_file = st.file_uploader("Upload an MRI Image", type=["jpg", "jpeg", "png"])

# Option 2: Enter image URL
image_url = st.text_input("Or enter an image URL:")

img = None
if uploaded_file:
    img = Image.open(uploaded_file).convert("RGB")
elif image_url:
    try:
        response = requests.get(image_url)
        img = Image.open(BytesIO(response.content)).convert("RGB")
    except:
        st.error("Unable to load image from the URL.")

# ===================== SIDE-BY-SIDE LAYOUT =====================
if img is not None:

    # Two columns for Input Image (left) and GradCAM (right)
    col1, col2 = st.columns(2)

    with col1:
        st.image(img, caption="Input MRI Image",width=400, use_container_width=False)

    if st.button("Classify Image"):
        with st.spinner("Classifying..."):
            pred_label, confidence, preds, gradcam_img = predict_and_visualize(img)

        st.success(f"Predicted Class: {pred_label} ({confidence:.2f}%)")

        with col2:
            st.image(gradcam_img, caption="Grad-CAM Heatmap Overlay", width=400, use_container_width=False)

        # Display probabilities
        st.subheader("Prediction Probabilities")
        for label, prob in zip(class_names, preds):
            st.write(f"{label}: {prob * 100:.0f}%")

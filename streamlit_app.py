
import json
import os
import numpy as np
import streamlit as st
import tensorflow as tf
import matplotlib.pyplot as plt

from PIL import Image
from tensorflow.keras.applications.resnet50 import preprocess_input

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Blood Cell AI | Explainable Classification",
    page_icon="🩸",
    layout="wide"
)

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

with open("website_config.json", "r") as f:
    config = json.load(f)

IMAGE_SIZE = config["image_size"]
CLASS_0 = config["class_index_0"]
CLASS_1 = config["class_index_1"]
THRESHOLD = config["threshold"]

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("website_model.keras")

model = load_model()

# --------------------------------------------------
# PREPROCESS IMAGE
# --------------------------------------------------

def preprocess_image(image):
    image = image.convert("RGB")
    image = image.resize((IMAGE_SIZE, IMAGE_SIZE))

    image_array = np.array(image, dtype=np.float32)
    image_array = preprocess_input(image_array)

    return np.expand_dims(image_array, axis=0)

# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

def predict_image(image):

    image_array = preprocess_image(image)
    prediction = model.predict(image_array, verbose=0).flatten()

    if len(prediction) == 1:

        score = float(prediction[0])

        if score >= THRESHOLD:
            predicted_class = CLASS_1
            confidence = score * 100
        else:
            predicted_class = CLASS_0
            confidence = (1 - score) * 100

    else:

        class_index = int(np.argmax(prediction))

        predicted_class = (
            CLASS_0 if class_index == 0 else CLASS_1
        )

        confidence = float(prediction[class_index]) * 100

    return predicted_class, confidence, image_array

# --------------------------------------------------
# FIND LAST CONVOLUTIONAL LAYER
# --------------------------------------------------

def find_last_conv_layer(layer):

    for sublayer in reversed(layer.layers):

        if isinstance(sublayer, tf.keras.Model):
            result = find_last_conv_layer(sublayer)

            if result is not None:
                return result

        if isinstance(sublayer, tf.keras.layers.Conv2D):
            return sublayer

    return None

# --------------------------------------------------
# GRAD-CAM
# --------------------------------------------------

def generate_gradcam(image_array):

    conv_layer = find_last_conv_layer(model)

    if conv_layer is None:
        raise ValueError("No convolutional layer found.")

    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[conv_layer.output, model.output]
    )

    with tf.GradientTape() as tape:

        conv_outputs, predictions = grad_model(image_array)

        if len(predictions.shape) == 2 and predictions.shape[-1] == 1:
            target = predictions[:, 0]
        else:
            target = predictions[:, tf.argmax(predictions[0])]

    gradients = tape.gradient(target, conv_outputs)

    weights = tf.reduce_mean(
        gradients,
        axis=(1, 2)
    )

    heatmap = tf.reduce_sum(
        conv_outputs * weights[:, None, None, :],
        axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)
    heatmap = heatmap[0]

    heatmap = heatmap / (
        tf.reduce_max(heatmap) + 1e-8
    )

    return heatmap.numpy()

# --------------------------------------------------
# DISPLAY GRAD-CAM
# --------------------------------------------------

def display_gradcam(original_image, heatmap):

    original_image = original_image.convert("RGB")

    original_image = original_image.resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    )

    original_array = np.array(original_image)

    heatmap_resized = tf.image.resize(
        heatmap[..., np.newaxis],
        (IMAGE_SIZE, IMAGE_SIZE)
    ).numpy().squeeze()

    fig, ax = plt.subplots(figsize=(6, 6))

    ax.imshow(original_array)
    ax.imshow(
        heatmap_resized,
        cmap="jet",
        alpha=0.45
    )

    ax.axis("off")

    st.pyplot(fig)
    plt.close(fig)

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.title("🩸 BloodCell AI")

    st.markdown(
        "### Explainable Blood Cell Classification"
    )

    st.markdown("---")

    page = st.radio(
        "Navigation",
        [
            "Home",
            "Analyze Image",
            "About Project"
        ]
    )

    st.markdown("---")

    st.caption(
        "Deep Learning | ResNet50 | Grad-CAM"
    )

# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

if page == "Home":

    st.title("🩸 Explainable AI Framework")

    st.subheader(
        "Microscopic Blood Cell Classification"
    )

    st.markdown(
        """
        This project uses Deep Learning to classify microscopic
        red blood cell images into two categories:

        - **Parasitized**
        - **Uninfected**

        The framework integrates image classification with
        Grad-CAM visualization to provide a visual explanation
        of the regions influencing the model's prediction.
        """
    )

    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Classification", "Binary")

    with col2:
        st.metric("Model", "ResNet50")

    with col3:
        st.metric("Explainability", "Grad-CAM")

    st.markdown("---")

    st.subheader("Project Workflow")

    st.markdown(
        """
        1. Upload a microscopic RBC image.
        2. Image preprocessing and normalization.
        3. ResNet50 feature extraction.
        4. Binary classification.
        5. Confidence score generation.
        6. Grad-CAM visualization.
        """
    )

    st.info(
        "Navigate to Analyze Image to test the model."
    )

# --------------------------------------------------
# ANALYSIS PAGE
# --------------------------------------------------

elif page == "Analyze Image":

    st.title("🔬 Blood Cell Image Analysis")

    st.write(
        "Upload a microscopic red blood cell image "
        "for classification and explainability."
    )

    uploaded_file = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")

        col1, col2 = st.columns([1, 1])

        with col1:

            st.subheader("Uploaded Image")

            st.image(
                image,
                use_container_width=True
            )

        with col2:

            st.subheader("Analysis")

            if st.button(
                "Analyze Image",
                type="primary",
                use_container_width=True
            ):

                with st.spinner(
                    "Analyzing image..."
                ):

                    try:

                        result, confidence, image_array = (
                            predict_image(image)
                        )

                        heatmap = generate_gradcam(
                            image_array
                        )

                        st.session_state["result"] = result
                        st.session_state["confidence"] = confidence
                        st.session_state["heatmap"] = heatmap
                        st.session_state["original_image"] = image

                    except Exception as e:

                        st.error(
                            f"Analysis failed: {e}"
                        )

        if "result" in st.session_state:

            st.markdown("---")

            st.subheader("Classification Result")

            result = st.session_state["result"]
            confidence = st.session_state["confidence"]

            if result == "Parasitized":

                st.error(
                    f"Prediction: {result}"
                )

            else:

                st.success(
                    f"Prediction: {result}"
                )

            st.metric(
                "Prediction Confidence",
                f"{confidence:.2f}%"
            )

            st.progress(
                min(
                    max(confidence / 100, 0.0),
                    1.0
                )
            )

            st.markdown("---")

            st.subheader("Explainable AI - Grad-CAM")

            st.write(
                "The heatmap highlights regions that contributed "
                "to the model's prediction. It is a visual "
                "explanation and not a biological segmentation."
            )

            display_gradcam(
                st.session_state["original_image"],
                st.session_state["heatmap"]
            )

# --------------------------------------------------
# ABOUT PAGE
# --------------------------------------------------

elif page == "About Project":

    st.title("About the Project")

    st.markdown(
        """
        ### Objective

        Develop an explainable Deep Learning framework for
        classification of microscopic red blood cell images
        into Parasitized and Uninfected categories.

        ### Model

        **ResNet50** is used as the selected classification
        model for the project.

        ### Image Preprocessing

        - RGB conversion
        - Resizing to model input dimensions
        - ResNet50 preprocessing

        ### Explainability

        Grad-CAM generates a heatmap from convolutional
        activations and gradients to visualize image regions
        associated with the model's output.

        ### Limitations

        This system is an academic project and is not a
        clinically validated diagnostic tool. Predictions
        should not be used for medical decisions.
        """
    )

    st.markdown("---")

    st.caption(
        "Explainable AI Framework for Microscopic "
        "Blood Cell Classification"
    )

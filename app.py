
import json
import os

import numpy as np
import streamlit as st
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from PIL import Image, ImageOps, ImageChops

from models import MLP, CNN


# =====================================
# 1. PAGE CONFIGURATION
# =====================================

st.set_page_config(

    page_title="Handwritten Digit Recognition",

    page_icon="🔢",

    layout="wide"

)

st.title("🔢 Handwritten Digit Recognition")

st.write(
    "An AI application using MNIST, "
    "Multi-Layer Perceptron and CNN."
)

ARTIFACTS = "artifacts"

DEVICE = torch.device("cpu")


# =====================================
# 2. LOAD TRAINED MODELS
# =====================================

@st.cache_resource
def load_models():

    mlp = MLP()

    cnn = CNN()

    mlp.load_state_dict(
        torch.load(
            os.path.join(
                ARTIFACTS,
                "mlp_model.pth"
            ),
            map_location=DEVICE,
            weights_only=True
        )
    )

    cnn.load_state_dict(
        torch.load(
            os.path.join(
                ARTIFACTS,
                "cnn_model.pth"
            ),
            map_location=DEVICE,
            weights_only=True
        )
    )

    mlp.eval()
    cnn.eval()

    return {

        "MLP": mlp,

        "CNN": cnn

    }


@st.cache_data
def load_metrics():

    with open(
        os.path.join(
            ARTIFACTS,
            "comparison.json"
        ),
        "r"
    ) as file:

        return json.load(file)


# =====================================
# 3. IMAGE PREPROCESSING
# =====================================

def preprocess_image(uploaded_image):

    image = uploaded_image.convert("L")

    # Detect light-background images
    if np.asarray(image).mean() > 127:

        image = ImageOps.invert(image)

    # Remove background noise
    image = image.point(
        lambda pixel: 255 if pixel > 40 else 0
    )

    # Find digit boundaries
    bbox = image.getbbox()

    if bbox is None:
        raise ValueError("No digit detected in image.")

    image = image.crop(bbox)

    # Preserve aspect ratio
    image.thumbnail(
        (20, 20),
        Image.Resampling.LANCZOS
    )

    # Place digit in 28 x 28 image
    canvas = Image.new(
        "L",
        (28, 28),
        0
    )

    x = (28 - image.width) // 2

    y = (28 - image.height) // 2

    canvas.paste(image, (x, y))

    # Convert to tensor
    array = np.asarray(
        canvas,
        dtype=np.float32
    ) / 255.0

    tensor = torch.from_numpy(
        array
    ).unsqueeze(0).unsqueeze(0)

    # Same normalization as training
    tensor = (
        tensor - 0.1307
    ) / 0.3081

    return tensor


# =====================================
# 4. PREDICTION FUNCTION
# =====================================

def predict_digit(model, image_tensor):

    with torch.inference_mode():

        outputs = model(image_tensor)

        probabilities = F.softmax(
            outputs,
            dim=1
        )

        confidence, prediction = (
            probabilities.max(dim=1)
        )

    return {

        "digit": int(prediction.item()),

        "confidence": float(
            confidence.item() * 100
        ),

        "probabilities": (
            probabilities.squeeze().numpy()
        )

    }


# =====================================
# 5. LOAD APPLICATION DATA
# =====================================

try:

    models = load_models()

    metrics = load_metrics()

except (FileNotFoundError, RuntimeError) as error:

    st.error(
        "Trained models not found. "
        "Run python train.py first."
    )

    st.stop()


# =====================================
# 6. SIDEBAR
# =====================================

st.sidebar.title("Navigation")

page = st.sidebar.radio(

    "Select Page",

    [

        "Digit Recognition",

        "Model Comparison",

        "Error Analysis"

    ]

)


# =====================================
# PAGE 1: DIGIT RECOGNITION
# =====================================

if page == "Digit Recognition":

    st.header("Upload a handwritten digit")

    uploaded_file = st.file_uploader(

        "Upload JPG, JPEG or PNG",

        type=["jpg", "jpeg", "png"]

    )

    selected_model = st.selectbox(

        "Choose AI Model",

        ["MLP", "CNN", "Both"]

    )

    if uploaded_file is not None:

        original_image = Image.open(
            uploaded_file
        )

        st.subheader("Uploaded Image")

        st.image(
            original_image,
            width=250
        )

        try:

            image_tensor = preprocess_image(
                original_image
            )

            if selected_model == "Both":

                selected_models = models

            else:

                selected_models = {
                    selected_model:
                    models[selected_model]
                }

            st.subheader("Prediction Results")

            columns = st.columns(
                len(selected_models)
            )

            for column, (name, model) in zip(
                columns,
                selected_models.items()
            ):

                result = predict_digit(
                    model,
                    image_tensor
                )

                with column:

                    st.metric(
                        label=f"{name} Prediction",
                        value=result["digit"]
                    )

                    st.progress(
                        result["confidence"] / 100
                    )

                    st.write(
                        f"Confidence: "
                        f"{result['confidence']:.2f}%"
                    )

                    st.write(
                        "Class probabilities"
                    )

                    st.bar_chart(
                        {
                            "Probability": (
                                result["probabilities"]
                            )
                        }
                    )

        except ValueError as error:

            st.warning(str(error))


# =====================================
# PAGE 2: MODEL COMPARISON
# =====================================

elif page == "Model Comparison":

    st.header("MLP vs CNN Performance")

    mlp_data = metrics["MLP"]

    cnn_data = metrics["CNN"]

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "MLP Accuracy",
            f"{mlp_data['accuracy']:.2f}%"
        )

        st.metric(
            "MLP Training Time",
            f"{mlp_data['training_time']:.2f} sec"
        )

    with col2:

        st.metric(
            "CNN Accuracy",
            f"{cnn_data['accuracy']:.2f}%"
        )

        st.metric(
            "CNN Training Time",
            f"{cnn_data['training_time']:.2f} sec"
        )

    st.subheader("Accuracy Comparison")

    st.bar_chart({

        "Accuracy (%)": {

            "MLP": mlp_data["accuracy"],

            "CNN": cnn_data["accuracy"]

        }

    })

    st.subheader("Training Time Comparison")

    st.bar_chart({

        "Training Time (seconds)": {

            "MLP": mlp_data["training_time"],

            "CNN": cnn_data["training_time"]

        }

    })

    st.subheader("Misclassified Images")

    st.write({

        "MLP": mlp_data["misclassified_count"],

        "CNN": cnn_data["misclassified_count"]

    })


# =====================================
# PAGE 3: ERROR ANALYSIS
# =====================================

elif page == "Error Analysis":

    st.header("Misclassified Image Analysis")

    selected_model = st.selectbox(

        "Select model",

        ["MLP", "CNN"]

    )

    error_path = os.path.join(

        ARTIFACTS,

        f"{selected_model.lower()}_errors.npz"

    )

    errors = np.load(error_path)

    images = errors["images"]

    labels = errors["labels"]

    predictions = errors["predictions"]

    if len(labels) == 0:

        st.success(
            "No misclassified images found."
        )

    else:

        st.write(
            f"Total misclassified images: {len(labels)}"
        )

        index = st.slider(

            "Select misclassified image",

            min_value=0,

            max_value=len(labels) - 1,

            value=0

        )

        # Undo MNIST normalization for display
        image = (
            images[index, 0] * 0.3081 + 0.1307
        )

        image = np.clip(
            image,
            0,
            1
        )

        col1, col2 = st.columns(2)

        with col1:

            st.image(
                image,
                width=250,
                caption="Misclassified MNIST image"
            )

        with col2:

            st.metric(
                "Actual Digit",
                int(labels[index])
            )

            st.metric(
                "Predicted Digit",
                int(predictions[index])
            )

            st.error(
                "The model predicted the wrong digit."
            )

        st.subheader("Explore More Errors")

        fig, axes = plt.subplots(
            2,
            5,
            figsize=(12, 5)
        )

        for i, ax in enumerate(axes.flat):

            ax.axis("off")

            if i < len(labels):

                display_image = (
                    images[i, 0] * 0.3081 + 0.1307
                )

                ax.imshow(
                    display_image,
                    cmap="gray"
                )

                ax.set_title(
                    f"Actual: {labels[i]}\n"
                    f"Predicted: {predictions[i]}"
                )

        plt.tight_layout()

        st.pyplot(fig)

        plt.close(fig)


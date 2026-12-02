# Explainable AI Framework for Microscopic Blood Cell Classification

An Explainable AI-based deep learning application for classifying microscopic red blood cell (RBC) images into **Parasitized** and **Uninfected** categories using CNN-based architectures and visual explanations through Grad-CAM.

## Overview

This project aims to develop a deep-learning-based framework for microscopic blood cell image classification. It explores multiple CNN architectures to identify whether a red blood cell image is classified as Parasitized or Uninfected.

Three models were implemented and evaluated:

- Custom CNN
- MobileNetV2
- ResNet50

ResNet50 achieved the highest test accuracy among the three models and was selected for the final web application. To improve interpretability, Grad-CAM (Gradient-weighted Class Activation Mapping) was integrated to visualize image regions that contribute to the model's prediction.

The final model is deployed through a Streamlit web application that allows users to upload microscopic images, obtain predictions and visualize Grad-CAM heatmaps.

## Project Objectives

- Develop a deep-learning-based system for microscopic RBC image classification.
- Classify images into Parasitized and Uninfected categories.
- Implement and compare multiple CNN architectures.
- Evaluate model performance using classification metrics.
- Integrate Explainable AI using Grad-CAM.
- Deploy the selected model through an interactive web application.

## Project Workflow

1. Dataset collection and organization.
2. Image preprocessing and preparation.
3. Training and evaluation of multiple CNN architectures.
4. Comparative model performance analysis.
5. Selection of the best-performing model.
6. Grad-CAM-based visual explanation.
7. Web application development.
8. Cloud deployment.

## Dataset

The project uses a microscopic red blood cell image dataset containing two classes:

| Class | Description |
|---|---|
| Parasitized | RBC images labelled as parasitized |
| Uninfected | RBC images labelled as uninfected |

Dataset Link : https://www.kaggle.com/datasets/iarunava/cell-images-for-detecting-malaria?utm_source=chatgpt.com

The dataset is used to train and evaluate the classification models.

## Models Implemented

### 1. Custom CNN

A custom Convolutional Neural Network was developed as a baseline model for the classification task. CNN layers learn spatial and visual features from microscopic images.

### 2. MobileNetV2

MobileNetV2 is a lightweight deep-learning architecture that utilizes depthwise separable convolutions, inverted residual connections and linear bottlenecks to improve computational efficiency.

### 3. ResNet50

ResNet50 is a deep convolutional neural network that uses residual connections to improve gradient flow and facilitate the training of deep architectures. It achieved the highest test accuracy in our experiments and was selected for deployment.

## Model Performance

The models were evaluated on the test dataset.

| Model | Test Accuracy |
|---|---:|
| Custom CNN | 95.72% |
| MobileNetV2 | 94.34% |
| ResNet50 | **96.20%** |

### Selected Model: ResNet50

ResNet50 was selected based on its performance in our comparative experiments.

- **Test Accuracy:** 96.20%
- **Validation Accuracy:** 96.54%

The final evaluation also considers precision, recall and F1-score.

## Explainable AI — Grad-CAM

Grad-CAM (Gradient-weighted Class Activation Mapping) is used to visualize the image regions that contribute to the model's classification.

It generates a heatmap based on gradients of the target class with respect to feature maps in a convolutional layer.

The Grad-CAM visualization helps users inspect which regions of an image influenced the model's prediction.

### Grad-CAM Workflow

1. Input the microscopic blood-cell image.
2. Pass the image through the trained ResNet50 model.
3. Calculate gradients corresponding to the target class.
4. Generate a class-specific activation heatmap.
5. Overlay the heatmap on the original image.
6. Display the prediction and visualization.

## Web Application

The trained ResNet50 model is integrated into a Streamlit web application.

### Application Features

- Upload microscopic blood-cell images.
- Image preprocessing for model inference.
- Classification using the trained ResNet50 model.
- Display predicted class.
- Display prediction confidence.
- Generate and display Grad-CAM visualization.
- Interactive web-based interface.

## Deployment

The application is deployed using Streamlit Community Cloud and connected to the project's GitHub repository.

**Live Application:**  
https://explainable-blood-cell-classifier-7qd372notrbtl76vjprizn.streamlit.app/

**GitHub Repository:**  
https://github.com/Kushal1972/Explainable-Blood-Cell-Classifier

## Technologies Used

- **Programming Language:** Python
- **Deep Learning:** TensorFlow / Keras
- **Computer Vision:** Image preprocessing and CNN-based classification
- **Models:** Custom CNN, MobileNetV2, ResNet50
- **Explainable AI:** Grad-CAM
- **Web Framework:** Streamlit
- **Visualization:** Matplotlib
- **Version Control:** Git and GitHub
- **Deployment:** Streamlit Community Cloud

## Limitations

- The model's performance depends on the quality and diversity of the training dataset.
- Generalization to images from different laboratories, microscopes or staining conditions may vary.
- Grad-CAM visualizations do not guarantee that the model relies on medically meaningful features.
- The application has not been clinically validated.
- The system is an educational and experimental prototype and is not intended to replace professional medical diagnosis.

## Future Scope

- Evaluate the model using more diverse microscopic image datasets.
- Perform external validation on data from different laboratories.
- Improve robustness and generalization.
- Explore additional explainability techniques.
- Optimize inference efficiency.
- Extend the classification framework to additional blood-cell or parasite-related categories.
- Conduct clinical validation before considering real-world medical applications.

## Conclusion

This project demonstrates the application of deep learning to microscopic blood-cell image classification. By implementing and comparing Custom CNN, MobileNetV2 and ResNet50, the project evaluates different architectures for binary classification.

ResNet50 achieved the highest test accuracy of 96.20% among the evaluated models. Grad-CAM was integrated to provide visual explanations of model predictions, and the selected model was deployed through a Streamlit web application.

The project combines machine learning, computer vision, Explainable AI and web deployment into an integrated framework for experimental microscopic image classification.

---

**Project Team**

- Kushal — 1024160003
- Uday Singh — 1024160031

**Batch:** 3P11  
**Faculty Guide:** Shekhar Malik

---

*Disclaimer: This application is an educational machine-learning project and is not a clinically validated diagnostic system.*

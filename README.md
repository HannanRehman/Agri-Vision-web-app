# Agri Vision: crop-condition detection (Streamlit)

Upload a photo of a banana, cauliflower, groundnut or radish leaf. The model draws boxes around the
conditions it finds and labels each one with a confidence score. It recognises 24 classes: healthy
leaves, diseases, pest damage and nutrient deficiency.

**Research prototype.** Final-year project, Department of Software Engineering, Mehran University of
Engineering and Technology, Jamshoro. The confidence score is a model output, not a diagnosis.

## Model

- EfficientDet-D0 (`tf_efficientdet_d0`, effdet 0.4.1), 640 × 640 input, CPU inference.
- Federated averaging across three simulated clients, then a staged grid search (configuration hash `c58e7543…`).
- Pooled validation: mAP50–95 59.64%, mAP50 83.99%. Display threshold 0.35, chosen on the validation split
  (maximum F1). Test-split results are pending.
- At startup the app verifies the checkpoint SHA256, class order and training configuration.

## Data

*Custom Workflow Object Detection* dataset, version 3, Multicrop Disease workspace, Roboflow Universe:
https://universe.roboflow.com/multicrop-disease/custom-workflow-object-detection-2nqxa/dataset/3

## Deploying

Streamlit Community Cloud: main file `streamlit_app.py`, Python **3.12** (required by the pinned CPU
PyTorch wheels in `requirements.txt`).

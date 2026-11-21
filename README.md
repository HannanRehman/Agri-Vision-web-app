# Agri Vision: crop-condition detection

**Live app: https://agri-vision-fl.streamlit.app** (access by invitation)

Upload a photo of a banana, cauliflower, groundnut or radish leaf. The model draws boxes around the
conditions it finds and labels each one with a confidence score. It recognises 24 classes: healthy
leaves, diseases, pest damage and nutrient deficiency.

**Research prototype.** Final-year project, Department of Software Engineering, Mehran University of
Engineering and Technology, Jamshoro. The confidence score is a model output, not a diagnosis. Check
results with an agricultural expert before acting on them.

## Model

- EfficientDet-D0 (`tf_efficientdet_d0`, effdet 0.4.1), 640 × 640 input, CPU inference.
- Trained with sample-weighted federated averaging across three simulated clients, followed by a staged
  grid search (configuration hash `c58e7543…`, best validation round 20).
- Pooled validation results: mAP50–95 59.64%, mAP50 83.99%.
- Results are shown at confidence ≥ 35%. This threshold was chosen on the validation split as the
  value with the highest F1 (precision 77.9%, recall 71.6%, F1 74.6%). Test-split results are pending.
- At startup the app verifies the checkpoint's SHA256, the class order and the training configuration
  (including input size) before it serves predictions.

## Data

Trained on the *Custom Workflow Object Detection* dataset, version 3, by MultiCrop Disease, published on
Roboflow Universe (2025):
https://universe.roboflow.com/multicrop-disease/custom-workflow-object-detection-2nqxa/dataset/3

The dataset is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This repository
contains only the trained model, not the dataset images. For training, the images were split across three
simulated federated clients; no images were altered.

## How the app works

| File | Purpose |
|---|---|
| `streamlit_app.py` | Streamlit entry point: loads the model, receives images from the page, returns detections |
| `agri_component.js` | Page logic of the original one-page site, sending images to Python instead of an HTTP API |
| `web_demo/static/` | The site's HTML, CSS and icon |
| `web_demo/inference.py` | Verified model loading and prediction |
| `web_demo/app.py` | Image checks (type, size, pixel limit, blank images) |
| `tuning/`, `comparison/` | Detector definitions used in training |
| `web_demo/models/` | Trained checkpoint and its training configuration |
| `web_demo/config.json` | Checkpoint and class-map fingerprints, threshold, limits |

## Privacy

Uploaded images are processed in memory and not stored.

## Limits

JPG, PNG or WebP, up to 10 MB and 20 megapixels. One image is analysed at a time; if the app is busy,
try again after a few seconds. After a period without visitors the app sleeps, and the first visit then
takes about a minute to wake it. Photos of other crops, or conditions outside the 24 classes, can produce
wrong or missing results.

## Running locally

Requires Python 3.12 on Linux x86_64 for the pinned CPU PyTorch wheels in `requirements.txt` (on other
systems, install `torch==2.14.0` and `torchvision==0.29.0` for your platform, then the remaining packages).

```
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Deploying

Streamlit Community Cloud: main file `streamlit_app.py`, Python **3.12**.

"""Agri Vision on Streamlit Community Cloud.

The page around the model is new; the model path is not. Image checks come from
web_demo.app.decode_image and predictions from web_demo.inference.Detector, the same
code the FastAPI site and its tests use (checkpoint SHA256, class order, training
configuration and input size are verified before the model serves anything).
Uploaded images are kept in memory only and never written to disk.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi import HTTPException  # noqa: E402
from PIL import ImageDraw, ImageFont  # noqa: E402
import streamlit as st  # noqa: E402

from web_demo.app import decode_image  # noqa: E402
from web_demo.inference import Detector  # noqa: E402

CROP_COLOURS = {'Banana': '#d4a017', 'Cauliflower': '#2e86c1', 'Groundnut': '#a04000', 'Radish': '#8e44ad'}
ALLOWED_TYPES = ['jpg', 'jpeg', 'png', 'webp']


@st.cache_resource(show_spinner='Loading the model. This can take a minute after the app wakes up.')
def get_detector():
    detector = Detector()
    detector.load()
    return detector


def analyse(detector, data):
    """Validate and run one image. Returns (result, decoded RGB image); raises HTTPException on bad input."""
    if len(data) > detector.config['max_upload_bytes']:
        raise HTTPException(413, 'This file is larger than 10 MB. Choose a smaller image.')
    image = decode_image(data, detector.config['max_pixels'])
    if not detector.lock.acquire(blocking=False):
        image.close()
        raise HTTPException(429, 'Another image is being analysed. Try again in a few seconds.')
    try:
        return detector.predict(image), image
    finally:
        detector.lock.release()


def draw_boxes(image, detections):
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    longest = max(annotated.size)
    width = max(2, round(longest/200))
    font = ImageFont.load_default(size=max(16, round(longest*0.035)))  # stays readable when shrunk to phone width
    for item in detections:
        colour = CROP_COLOURS.get(item['crop'], '#27ae60')
        x1, y1, x2, y2 = item['box']
        draw.rectangle([x1, y1, x2, y2], outline=colour, width=width)
        label = f"{item['condition']} {item['confidence']*100:.0f}%"
        left, top, right, bottom = draw.textbbox((x1, y1), label, font=font)
        top_edge = max(0, y1-(bottom-top)-2*width)
        draw.rectangle([x1, top_edge, x1+(right-left)+2*width, top_edge+(bottom-top)+2*width], fill=colour)
        draw.text((x1+width, top_edge+width-(top-y1)), label, fill='white', font=font)
    return annotated


def main():
    st.set_page_config(page_title='Agri Vision', page_icon='🌱', layout='centered')
    st.title('Agri Vision')
    st.write('Upload a photo of a **banana, cauliflower, groundnut or radish** leaf. The model marks the '
             'conditions it finds and gives each one a confidence score.')
    st.caption('Research prototype from a final-year project. The confidence score is a model output, not a '
               'diagnosis; check results with an agricultural expert. Images are processed in memory and not stored.')

    try:
        detector = get_detector()
    except Exception:
        st.error('The model is unavailable. Try again later or contact the maintainers.')
        st.stop()
    cfg = detector.config

    upload = st.file_uploader('Choose a JPG, PNG or WebP image (up to 10 MB)', type=ALLOWED_TYPES)
    if upload is None:
        st.info('Supported crops: Banana, Cauliflower, Groundnut, Radish (24 conditions in total).')
    else:
        try:
            with st.spinner('Analysing the image…'):
                result, image = analyse(detector, upload.getvalue())
        except HTTPException as error:
            st.error(error.detail)
        else:
            detections = result['detections']
            st.image(draw_boxes(image, detections), width='stretch')
            image.close()
            if detections:
                st.success(f"{len(detections)} detection{'s' if len(detections) != 1 else ''} found.")
                st.table([{'Crop': d['crop'], 'Condition': d['condition'], 'Confidence': f"{d['confidence']*100:.1f}%"}
                              for d in detections], hide_index=True)
            else:
                st.warning('No condition was detected with enough confidence. Try a closer, well-lit photo of '
                           'a single leaf from a supported crop.')
            st.caption(f"Processed in {result['inference_ms']/1000:.1f} s.")

    with st.expander('About the model'):
        status = 'validated on the validation split' if cfg['threshold_validated'] else 'not yet validated'
        st.markdown(
            f"- Model: {cfg['display_name']}, {cfg['input_size']} × {cfg['input_size']} input, CPU\n"
            f"- Trained with federated averaging across three simulated clients\n"
            f"- Validation results: mAP50–95 59.64%, mAP50 83.99%\n"
            f"- Results shown at confidence ≥ {cfg['display_threshold']*100:.0f}% ({status})\n"
            f"- Dataset: Custom Workflow Object Detection v3, Multicrop Disease workspace, Roboflow Universe")
        if cfg['provisional']:
            st.warning('Provisional model: not the final selected checkpoint.')


if __name__ == '__main__':
    main()

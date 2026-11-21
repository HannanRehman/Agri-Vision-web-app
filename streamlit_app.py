"""Agri Vision on Streamlit Community Cloud, showing the original one-page site.

The page is the project's own web_demo/static site (index.html, styles.css and the app.js
logic in agri_component.js), mounted as a Streamlit component. Only the transport changes:
the browser sends the image to this script instead of POST /api/predict. The model path is
the tested one: image checks from web_demo.app.decode_image and predictions from
web_demo.inference.Detector (checkpoint SHA256, class order, training configuration and
input size are verified before the model serves anything). Images stay in memory only.
"""
import base64
import binascii
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi import HTTPException  # noqa: E402
import streamlit as st  # noqa: E402

from web_demo.app import ALLOWED_TYPES, decode_image  # noqa: E402
from web_demo.inference import Detector  # noqa: E402

STATIC = ROOT/'web_demo/static'
COMPONENT_KEY = 'agri_vision'
RESPONSE_KEY = 'agri_vision_response'

# Streamlit's own page chrome is hidden so the original site fills the window.
PAGE_CSS = """<style>
[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"], #MainMenu {display:none !important;}
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {background:#f6f9f5;}
[data-testid="stMainBlockContainer"], .block-container {padding:0 !important; max-width:none !important;}
[data-testid="stVerticalBlock"] {gap:0 !important;}
</style>"""


@st.cache_resource(show_spinner=False)
def get_detector():
    detector = Detector()
    detector.load()
    return detector


@st.cache_resource(show_spinner=False)
def model_status():
    return {'loaded': False, 'failed': False}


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


def handle_request(detector, request):
    """Turn one browser request {id, type, data(base64)} into the response the page expects."""
    started = time.perf_counter()
    response = {'id': str(request.get('id', ''))[:64]}
    try:
        if request.get('type') not in ALLOWED_TYPES:
            raise HTTPException(415, 'Choose a JPG, PNG or WebP image.')
        encoded = request.get('data')
        if not isinstance(encoded, str) or len(encoded) > (detector.config['max_upload_bytes']*4)//3+8:
            raise HTTPException(413, 'This file is larger than 10 MB. Choose a smaller image.')
        try:
            data = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError):
            raise HTTPException(400, 'This image could not be read. Try a different JPG, PNG or WebP file.') from None
        result, image = analyse(detector, data)
        image.close()
        result['processing_ms'] = round((time.perf_counter()-started)*1000, 1)
        response.update(ok=True, result=result)
    except HTTPException as error:
        response.update(ok=False, status=error.status_code, detail=error.detail)
    except Exception:
        response.update(ok=False, status=500, detail='The image could not be processed. Try again.')
    return response


@st.cache_resource(show_spinner=False)
def site_component():
    html = (STATIC/'index.html').read_text(encoding='utf-8')
    body = html.split('<body>', 1)[1].rsplit('</body>', 1)[0]
    leaf = 'data:image/svg+xml;base64,' + base64.b64encode((STATIC/'leaf.svg').read_bytes()).decode()
    body = re.sub(r'<script\b.*?</script>', '', body.replace('/static/leaf.svg', leaf), flags=re.S)
    # The site's CSS targets the whole document; inside the component's shadow root the
    # document-level selectors become the host and a page wrapper. Nothing else changes.
    css = (STATIC/'styles.css').read_text(encoding='utf-8')
    css = css.replace(':root{', ':host{display:block;', 1).replace('}body{', '}.av-page{', 1)
    js = (ROOT/'agri_component.js').read_text(encoding='utf-8')
    return st.components.v2.component('agri_vision_site', html=f'<div class="av-page">{body}</div>', css=css, js=js)


def main():
    st.set_page_config(page_title='Agri Vision — Crop health, in focus', page_icon='🌱', layout='wide')
    st.html(PAGE_CSS)
    status = model_status()
    detector = get_detector() if status['loaded'] else None
    info = detector.public_info() if detector else dict(ready=False, state='unavailable' if status['failed'] else 'loading')

    result = site_component()(key=COMPONENT_KEY, data={'info': info, 'response': st.session_state.get(RESPONSE_KEY)},
                              on_image_change=lambda: None)
    # A browser request arrives as a one-run trigger: answer it, then re-render with the response.
    request = getattr(result, 'image', None)
    if detector and isinstance(request, dict):
        st.session_state[RESPONSE_KEY] = handle_request(detector, request)
        st.rerun()

    # First visit after a cold start: the page shows "Loading model" while the model loads.
    if detector is None and not status['failed']:
        try:
            get_detector()
            status['loaded'] = True
        except Exception:
            status['failed'] = True
        st.rerun()


if __name__ == '__main__':
    main()

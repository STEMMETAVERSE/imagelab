import streamlit as st
import cv2
import numpy as np
from PIL import Image
from io import BytesIO

st.set_page_config(
    page_title="Inside the Image | School Tech Fair",
    page_icon="🔬",
    layout="wide",
)

# ----------------------------- Page styling -----------------------------
st.markdown("""
<style>
    .main {background: #f7f9fc;}
    .hero {
        padding: 1.25rem 1.5rem;
        border-radius: 18px;
        background: linear-gradient(120deg, #102a43, #176b87);
        color: white;
        margin-bottom: 1rem;
    }
    .hero h1 {color: white; margin-bottom: .25rem;}
    .hero p {color: #e6f4f7; margin-bottom: 0;}
    .step {
        background: white;
        border: 1px solid #dce5ed;
        border-radius: 12px;
        padding: 12px 14px;
        margin: 6px 0;
    }
    .small-note {color: #526579; font-size: .9rem;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <h1>🔬 INSIDE THE IMAGE</h1>
  <p>Discover how a computer vision system transforms pixels into sketches,
  cartoons, colour maps and face-detection boxes.</p>
</div>
""", unsafe_allow_html=True)

# ----------------------------- Image functions -----------------------------
COLORMAPS = [
    ("HSV", cv2.COLORMAP_HSV),
    ("AUTUMN", cv2.COLORMAP_AUTUMN),
    ("BONE", cv2.COLORMAP_BONE),
    ("JET", cv2.COLORMAP_JET),
    ("WINTER", cv2.COLORMAP_WINTER),
    ("RAINBOW", cv2.COLORMAP_RAINBOW),
    ("OCEAN", cv2.COLORMAP_OCEAN),
    ("SUMMER", cv2.COLORMAP_SUMMER),
    ("TURBO", cv2.COLORMAP_TURBO),
    ("SPRING", cv2.COLORMAP_SPRING),
    ("COOL", cv2.COLORMAP_COOL),
    ("HOT", cv2.COLORMAP_HOT),
    ("PINK", cv2.COLORMAP_PINK),
    ("PARULA", getattr(cv2, "COLORMAP_PARULA", cv2.COLORMAP_VIRIDIS)),
]

@st.cache_resource
def load_face_detector():
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(cascade_path)
    if detector.empty():
        raise RuntimeError("Could not load the Haar cascade face detector.")
    return detector

def to_bgr(rgb_image):
    return cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)

def to_rgb(bgr_image):
    return cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)

def make_sketch(bgr_image):
    gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
    inverted = 255 - gray
    blurred = cv2.GaussianBlur(inverted, (21, 21), 0)
    return cv2.divide(gray, 255 - blurred, scale=220)

def make_cartoon(bgr_image):
    # Work in RGB for the final colour image.
    rgb = to_rgb(bgr_image)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    smooth = cv2.medianBlur(gray, 7)
    edges = cv2.adaptiveThreshold(
        smooth, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY, blockSize=9, C=2
    )
    colour_edges = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)
    return cv2.bitwise_and(rgb, colour_edges)

def detect_faces(bgr_image, scale_factor=1.3, min_neighbors=5):
    detector = load_face_detector()
    output = bgr_image.copy()
    gray = cv2.cvtColor(output, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(
        gray, scaleFactor=scale_factor, minNeighbors=min_neighbors,
        minSize=(30, 30)
    )
    for (x, y, w, h) in faces:
        cv2.rectangle(output, (x, y), (x + w, y + h), (255, 255, 0), 2)
    return output, len(faces)

def make_colormap_grid(bgr_image):
    # Resize once to keep the 4 x 4 demonstration readable.
    h, w = bgr_image.shape[:2]
    scale = min(0.35, 520 / max(h, w))
    scale = max(scale, 0.12)
    small = cv2.resize(
        bgr_image, None, fx=scale, fy=scale,
        interpolation=cv2.INTER_AREA
    )
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    tiles = [cv2.applyColorMap(gray, cmap) for _, cmap in COLORMAPS]
    tiles.extend([small, cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)])
    tile_h, tile_w = small.shape[:2]
    canvas = np.zeros((tile_h * 4, tile_w * 4, 3), dtype=np.uint8)
    for idx, tile in enumerate(tiles):
        row, col = divmod(idx, 4)
        canvas[row*tile_h:(row+1)*tile_h, col*tile_w:(col+1)*tile_w] = tile
    return canvas

def image_bytes(rgb):
    image = Image.fromarray(rgb)
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()

# ----------------------------- Sidebar -----------------------------
with st.sidebar:
    st.header("🎛️ Fair demo controls")
    source = st.radio("Choose an image source", ["Upload a picture", "Take a camera snapshot"])
    st.markdown("---")
    st.subheader("What should we explore?")
    selected_view = st.selectbox(
        "Image-processing experiment",
        [
            "Face detection",
            "Pencil sketch",
            "Cartoon effect",
            "Colour-map laboratory",
            "Compare all transformations",
            "Pixel laboratory",
        ],
    )
    st.markdown("---")
    st.caption("Privacy tip: use a volunteer who has agreed to take part. Images are processed in this app session; avoid uploading sensitive photos.")

# ----------------------------- Image input -----------------------------
uploaded_rgb = None
if source == "Upload a picture":
    uploaded = st.file_uploader(
        "Upload a JPG, JPEG or PNG image",
        type=["jpg", "jpeg", "png"],
        help="A clear, front-facing photo works best for the face-detection experiment."
    )
    if uploaded is not None:
        try:
            uploaded_rgb = np.array(Image.open(uploaded).convert("RGB"))
        except Exception as exc:
            st.error(f"Could not read that image: {exc}")
else:
    camera_file = st.camera_input(
        "Take a snapshot",
        help="This captures a still image, rather than running a continuous live video stream."
    )
    if camera_file is not None:
        uploaded_rgb = np.array(Image.open(camera_file).convert("RGB"))

if uploaded_rgb is None:
    st.info("👈 Choose an image source in the sidebar, then upload or capture a picture to begin.")
    st.subheader("What happens inside the app?")
    cols = st.columns(4)
    descriptions = [
        ("1. Capture", "A camera or uploaded file supplies the image."),
        ("2. Convert", "The image is represented as a grid of pixel values."),
        ("3. Process", "OpenCV applies mathematical operations to those pixels."),
        ("4. Display", "The transformed image is shown so we can compare results."),
    ]
    for col, (heading, body) in zip(cols, descriptions):
        with col:
            st.markdown(f'<div class="step"><b>{heading}</b><br>{body}</div>', unsafe_allow_html=True)
    st.stop()

# Limit extremely large images for smooth performance while preserving proportions.
height, width = uploaded_rgb.shape[:2]
max_dimension = 1600
if max(height, width) > max_dimension:
    factor = max_dimension / max(height, width)
    uploaded_rgb = cv2.resize(
        uploaded_rgb, None, fx=factor, fy=factor,
        interpolation=cv2.INTER_AREA
    )

bgr = to_bgr(uploaded_rgb)
st.caption(f"Image dimensions: **{uploaded_rgb.shape[1]} × {uploaded_rgb.shape[0]} pixels**")

# ----------------------------- Learning content and results -----------------------------
if selected_view == "Face detection":
    st.subheader("👤 Face detection: finding patterns, not identifying people")
    st.write("The Haar Cascade scans the grayscale image at different scales for visual patterns that may match a face. It draws a rectangle around each detected region; it does not identify who the person is.")
    c1, c2 = st.columns(2)
    result, count = detect_faces(bgr)
    with c1:
        st.image(uploaded_rgb, caption="Original image", use_container_width=True)
    with c2:
        st.image(to_rgb(result), caption=f"Detected face regions: {count}", use_container_width=True)
    st.markdown("**Try this:** Move farther from the camera, turn slightly sideways, or change the lighting. Does the detector still find the face?")
    with st.expander("How does the detector work?"):
        st.markdown("""
        1. Convert the colour image to grayscale.
        2. Scan many overlapping rectangular regions at several sizes.
        3. Compare patterns of light and dark areas with patterns learned during training.
        4. Return regions that pass the detector's thresholds.

        A detection is a prediction, not proof. False positives and missed faces are possible.
        """)

elif selected_view == "Pencil sketch":
    st.subheader("✏️ Pencil sketch: separating tones")
    st.write("The effect uses grayscale, inversion, Gaussian blur and division to create a pencil-like result.")
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    inverted = 255 - gray
    blurred = cv2.GaussianBlur(inverted, (21, 21), 0)
    result = make_sketch(bgr)
    tabs = st.tabs(["Original", "Grayscale", "Inverted", "Blurred", "Final sketch"])
    images = [uploaded_rgb, gray, inverted, blurred, result]
    for tab, img, label in zip(tabs, images, ["Original", "Grayscale", "Inverted", "Blurred", "Sketch"]):
        with tab:
            st.image(img, caption=label, use_container_width=True, clamp=True)
    st.code("sketch = cv2.divide(gray, 255 - blurred, scale=220)", language="python")
    st.caption("The blur creates a soft tonal layer. Dividing the grayscale image by the inverted blur emphasises edges and lighter areas.")

elif selected_view == "Cartoon effect":
    st.subheader("🎨 Cartoon effect: smoothing and edge detection")
    st.write("The image is smoothed to reduce small details. Adaptive thresholding then creates bold edges, which are combined with the original colours.")
    rgb = to_rgb(bgr)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    smooth = cv2.medianBlur(gray, 7)
    edges = cv2.adaptiveThreshold(
        smooth, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY, blockSize=9, C=2
    )
    cartoon_rgb = make_cartoon(bgr)
    c1, c2 = st.columns(2)
    with c1:
        st.image(uploaded_rgb, caption="Original image", use_container_width=True)
        st.image(smooth, caption="1. Median blur: smooths small variations", use_container_width=True, clamp=True)
    with c2:
        st.image(edges, caption="2. Adaptive threshold: creates edge-like regions", use_container_width=True, clamp=True)
        st.image(cartoon_rgb, caption="3. Combined cartoon effect", use_container_width=True)
    with st.expander("Key idea: adaptive thresholding"):
        st.write("Instead of using one brightness cutoff for the whole image, adaptive thresholding calculates a local cutoff from nearby pixels. This can preserve edges when lighting varies across the image.")

elif selected_view == "Colour-map laboratory":
    st.subheader("🌈 Colour-map laboratory: the same data, different colours")
    st.write("OpenCV first converts the image to grayscale. Each colour map then assigns a different colour to each intensity value. The colours are visual encodings; they do not reveal new information that was not in the grayscale image.")
    grid_rgb = to_rgb(make_colormap_grid(bgr))
    st.image(grid_rgb, caption="Colour-map grid (14 colour maps, original image and grayscale)", use_container_width=True)
    with st.expander("What do the colours mean?"):
        st.write("Each pixel has a grayscale intensity from 0 (dark) to 255 (bright). A colour map uses a lookup table to replace each intensity with a colour. This is useful for visualising patterns in scientific images, depth maps and heat maps.")
    st.markdown("**Challenge:** Find a region that is hard to distinguish in grayscale. Which colour map makes its boundaries easiest to see?")

elif selected_view == "Compare all transformations":
    st.subheader("🧪 One image, five different computer-vision operations")
    face_img, face_count = detect_faces(bgr)
    results = [
        ("Original", uploaded_rgb),
        ("Pencil sketch", make_sketch(bgr)),
        ("Cartoon", make_cartoon(bgr)),
        ("Face detection", to_rgb(face_img)),
        ("Colour maps", to_rgb(make_colormap_grid(bgr))),
    ]
    for start in range(0, len(results), 2):
        cols = st.columns(2)
        for col, (name, result_img) in zip(cols, results[start:start+2]):
            with col:
                st.image(result_img, caption=name, use_container_width=True, clamp=True)
    st.caption(f"Face detector returned {face_count} candidate face region(s).")

else:
    st.subheader("🔬 Pixel laboratory: an image is a matrix of numbers")
    st.write("A digital colour image is usually stored as three values per pixel: red, green and blue (RGB). Each channel commonly ranges from 0 to 255.")
    y = st.slider("Choose pixel row (Y)", 0, uploaded_rgb.shape[0] - 1, uploaded_rgb.shape[0] // 2)
    x = st.slider("Choose pixel column (X)", 0, uploaded_rgb.shape[1] - 1, uploaded_rgb.shape[1] // 2)
    pixel = uploaded_rgb[y, x]
    r, g, b = [int(v) for v in pixel]
    c1, c2 = st.columns([1, 1])
    with c1:
        st.image(uploaded_rgb, caption="Original image", use_container_width=True)
        st.markdown(f"Selected pixel: **(x={x}, y={y})**")
        st.markdown(f"RGB values: **R={r}, G={g}, B={b}**")
        st.markdown(f"Hex colour: **#{r:02X}{g:02X}{b:02X}**")
    with c2:
        st.markdown(
            f'<div style="height:150px;border-radius:14px;border:1px solid #9aa;'
            f'background:rgb({r},{g},{b});"></div>',
            unsafe_allow_html=True
        )
        st.write("The coloured swatch is the exact colour represented by those three channel values.")
        st.code(f"image[y, x] = [{r}, {g}, {b}]  # RGB", language="python")
    st.markdown("**Think about it:** What happens to the displayed colour if you set all three channel values to 0? What if you set them all to 255?")

# ----------------------------- Download -----------------------------
st.markdown("---")
st.subheader("📥 Take the result away")
if selected_view == "Face detection":
    downloadable = to_rgb(detect_faces(bgr)[0])
elif selected_view == "Pencil sketch":
    downloadable = make_sketch(bgr)
elif selected_view == "Cartoon effect":
    downloadable = make_cartoon(bgr)
elif selected_view == "Colour-map laboratory":
    downloadable = to_rgb(make_colormap_grid(bgr))
else:
    downloadable = uploaded_rgb

st.download_button(
    "Download the displayed result as PNG",
    data=image_bytes(downloadable),
    file_name="inside_the_image_result.png",
    mime="image/png",
)

st.markdown("---")
st.markdown("""
<div class="small-note">
<b>Important:</b> This is an educational demonstration, not a security or identity system.
Face detection may be inaccurate and can behave differently across lighting, pose and image quality.
The camera option captures a still snapshot; it does not stream continuous video.
</div>
""", unsafe_allow_html=True)

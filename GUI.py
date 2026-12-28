import os
import io

import cv2
import numpy as np
import streamlit as st
import torch
from PIL import Image

try:
    import segmentation_models_pytorch as smp
except ImportError:
    smp = None

# ==========================================================
# GeoScene AI - Streamlit GUI (Segmentation only)
# Loads the checkpoints saved by the segmentation training notebook.
# ==========================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def pretty(name):
    return name.replace("_", " ").title()


# ==========================================================
st.set_page_config(page_title="GeoScene AI", page_icon="⭐", layout="wide")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Press+Start+2P&family=Fredoka:wght@400;500;600;700&display=swap');

:root {
  --blue: #2f5fb3;
  --blue-dark: #1f4287;
  --blue-deep: #16315f;
  --panel: #1a2d57;
  --yellow: #ffd23f;
  --yellow-dark: #e0a500;
  --ink: #101a33;
  --light: #eaf2ff;
}

html, body, [class*="css"], .stApp {
  font-family: 'Fredoka', sans-serif !important;
}
.stApp {
  background:
    radial-gradient(circle at 20% 10%, rgba(255,255,255,0.10) 0 2px, transparent 3px) 0 0 / 90px 90px,
    radial-gradient(circle at 70% 60%, rgba(255,255,255,0.08) 0 2px, transparent 3px) 0 0 / 130px 130px,
    linear-gradient(180deg, var(--blue) 0%, var(--blue-dark) 100%);
  color: var(--light);
}
header[data-testid="stHeader"] { background: transparent; }

h1, h2, h3, .pixel {
  font-family: 'Press Start 2P', monospace !important;
  letter-spacing: 1px;
}

/* Title banner */
.title-wrap { text-align: center; padding: 10px 0 4px 0; }
.title-wrap .pixel-title {
  font-family: 'Press Start 2P', monospace;
  color: var(--yellow);
  font-size: 2.1rem;
  text-shadow: 4px 4px 0 var(--ink);
  margin: 0;
}
.title-wrap .sub {
  color: var(--light); font-weight: 500; margin-top: 10px; font-size: 1.05rem;
}
.star { color: var(--yellow); text-shadow: 2px 2px 0 var(--ink); }

/* Cards */
.card {
  background: var(--panel);
  border: 4px solid var(--yellow);
  border-radius: 22px;
  padding: 18px 22px;
  box-shadow: 0 6px 0 var(--ink);
  margin-bottom: 18px;
}
.card h3 {
  color: var(--yellow); font-size: 0.85rem; margin: 0 0 12px 0;
}

/* Result headline */
.result-name {
  font-family: 'Press Start 2P', monospace;
  color: var(--yellow);
  font-size: 1.5rem;
  text-shadow: 3px 3px 0 var(--ink);
  line-height: 1.5;
}
.big-conf {
  font-family: 'Press Start 2P', monospace;
  color: #fff; font-size: 1.1rem; margin-top: 6px;
}

/* Confidence bars */
.bar-row { margin: 12px 0; }
.bar-label {
  display: flex; justify-content: space-between;
  font-weight: 600; margin-bottom: 4px; color: var(--light);
}
.bar-track {
  height: 22px; background: var(--blue-deep);
  border: 3px solid var(--ink); border-radius: 12px; overflow: hidden;
}
.bar-fill { height: 100%; border-radius: 8px; }
.bar-gold { background: repeating-linear-gradient(90deg, var(--yellow) 0 14px, #ffe27a 14px 16px); }
.bar-blue { background: repeating-linear-gradient(90deg, #7fb2ff 0 14px, #a9ccff 14px 16px); }

/* Fun fact */
.fact {
  background: #fff6cf; color: var(--ink);
  border: 4px solid var(--yellow-dark); border-radius: 18px;
  padding: 14px 18px; box-shadow: 0 5px 0 var(--ink);
  font-weight: 500; font-size: 1.05rem;
}
.fact b { font-family: 'Press Start 2P', monospace; font-size: 0.7rem; color: #b07a00; }

/* Info chips */
.chip {
  display: inline-block; background: var(--yellow); color: var(--ink);
  border: 3px solid var(--ink); border-radius: 999px;
  padding: 4px 12px; margin: 3px 6px 3px 0; font-weight: 700; font-size: 0.9rem;
}
.warn {
  background: #ffe3a3; color: var(--ink); border: 3px solid var(--yellow-dark);
  border-radius: 14px; padding: 10px 14px; font-weight: 600; margin: 10px 0;
}

/* Buttons: yellow like the stars */
.stButton > button, div[data-testid="stButton"] button, .stDownloadButton > button, div[data-testid="stFileUploader"] button {
  background: linear-gradient(180deg, #ffe27a, var(--yellow)) !important;
  color: var(--ink) !important;
  font-family: 'Press Start 2P', monospace !important;
  font-size: 0.7rem !important;
  border: 4px solid var(--ink) !important;
  border-radius: 16px !important;
  box-shadow: 0 5px 0 var(--ink) !important;
  padding: 0.7rem 1.1rem !important;
  transition: transform .08s, box-shadow .08s;
}
.stButton > button:hover, div[data-testid="stButton"] button:hover, div[data-testid="stFileUploader"] button:hover {
  transform: translateY(-2px); box-shadow: 0 7px 0 var(--ink) !important;
  color: var(--ink) !important;
}
.stButton > button:active, div[data-testid="stButton"] button:active { transform: translateY(4px); box-shadow: 0 1px 0 var(--ink) !important; }

/* File uploader */
div[data-testid="stFileUploader"] section {
  background: var(--panel); border: 4px dashed var(--yellow); border-radius: 22px;
}
div[data-testid="stFileUploader"] label, div[data-testid="stFileUploader"] small,
div[data-testid="stFileUploader"] span { color: var(--light) !important; }

section[data-testid="stSidebar"], div[data-testid="collapsedControl"] { display: none !important; }

/* Inputs */
div[data-baseweb="select"] > div, .stTextInput input {
  background: var(--panel) !important; border: 3px solid var(--yellow) !important;
  border-radius: 14px !important; color: var(--light) !important;
}
.stRadio label, .stCheckbox label, .stSlider label, .stSelectbox label { color: var(--light) !important; font-weight: 600; }

/* Images */
div[data-testid="stImage"] img {
  border: 5px solid var(--yellow); border-radius: 18px; box-shadow: 0 6px 0 var(--ink);
}


/* Button labels inherit the pixel font / colour of the button itself */
.stButton button *, div[data-testid="stButton"] button * {
  font-family: inherit !important; color: inherit !important; font-size: inherit !important;
}

/* Model picker = row of themed buttons (selected one is yellow, others dark) */
[class*="st-key-pick_"] button {
  background: var(--panel) !important;
  color: var(--yellow) !important;
  border: 4px solid var(--yellow) !important;
  box-shadow: 0 5px 0 var(--ink) !important;
  font-size: 0.55rem !important;
  min-height: 3.4rem !important;
  padding: 0.6rem 0.4rem !important;
  line-height: 1.5 !important;
}
[class*="st-key-pick_"] button:hover {
  background: #24407a !important;
  color: #ffe27a !important;
}
[class*="st-key-pick_"] button[kind="primary"],
[class*="st-key-pick_"] button[data-testid="stBaseButton-primary"] {
  background: linear-gradient(180deg, #ffe27a, var(--yellow)) !important;
  color: var(--ink) !important;
  border: 4px solid var(--ink) !important;
}

/* Top-3 text block */
.top3 {
  background: var(--panel);
  border: 4px solid var(--yellow);
  border-radius: 22px;
  box-shadow: 0 6px 0 var(--ink);
  padding: 18px 24px;
  margin-top: 10px;
}
.top3 .t3-title {
  font-family: 'Press Start 2P', monospace;
  color: var(--yellow);
  font-size: 0.85rem;
  text-shadow: 2px 2px 0 var(--ink);
}
.top3 .t3-line {
  border-top: 4px dashed var(--yellow);
  opacity: .55;
  margin: 12px 0 8px 0;
}
.top3 .t3-row {
  font-family: 'Press Start 2P', monospace;
  color: var(--light);
  font-size: 0.8rem;
  line-height: 2.4;
}
.top3 .t3-row .rank { color: var(--yellow); text-shadow: 2px 2px 0 var(--ink); }
.top3 .t3-row .pct  { color: #fff; }
.top3 .t3-row.first .name { color: var(--yellow); }
hr { border-color: var(--yellow) !important; opacity: .4; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ==========================================================
# SEGMENTATION (new part)
# Uses the checkpoints saved by geoscene_ai_segmentation_training.
# ==========================================================
SEG_MODEL_DIR = r"D:\CNN_4Project\GeoScene_AI\Models_Seg"
SEG_MODEL_NAMES = ["deeplabv3plus_resnet50", "unet_resnet50"]       # best model first
SEG_LABELS = {
    "unet_resnet50": "U-Net ResNet50",
    "deeplabv3plus_resnet50": "DeepLabV3+ ResNet50",
    "ensemble": "Ensemble",
}
SEG_TILE = 512          # tile size used in training
SEG_STRIDE = 384        # overlapping tiles (128 px overlap) to avoid visible seams
SEG_MAX_SIDE = 2048     # bigger images are shrunk to this side for speed
SEG_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
SEG_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

SEG_FACTS = {
    "background": ("🌾", "Background means everything that is not one of the four target objects: fields, grass, bare soil and other open land."),
    "building": ("🏠", "Buildings are recognised from above by sharp rectangular roof edges and the shadow they cast on one side."),
    "woodland": ("🌲", "Woodland looks like a rough, dark green texture from above, very different from the smooth look of fields."),
    "water": ("🌊", "Water bodies are usually smooth and dark or blue, which is why rivers and lakes are among the easiest things to segment."),
    "road": ("🛣️", "Roads are thin, long and connected, which makes them the hardest class: a few pixels of error can break a road apart."),
}


def build_seg_model(ckpt):
    """Rebuild the exact architecture that was trained (no download needed)."""
    model_cls = getattr(smp, ckpt["arch"])
    model = model_cls(
        encoder_name=ckpt["encoder"],
        encoder_weights=None,
        in_channels=3,
        classes=ckpt["num_classes"],
    )
    return model.to(device)


@st.cache_resource(show_spinner=False)
def load_seg_model(model_name, model_dir):
    path = os.path.join(model_dir, f"{model_name}_best_seg.pth")
    if not os.path.exists(path):
        return None
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_seg_model(ckpt)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    meta = {
        "class_names": ckpt["class_names"],
        "class_colors": np.array(ckpt["class_colors"], dtype=np.uint8),
        "num_classes": ckpt["num_classes"],
        "best_val_miou": ckpt.get("best_val_miou"),
        "best_val_pixel_acc": ckpt.get("best_val_pixel_acc"),
    }
    return model, meta


def prepare_seg_image(image):
    """Very small images are enlarged to the training tile size; huge ones are shrunk."""
    w, h = image.size
    longest = max(w, h)
    if longest < SEG_TILE:
        scale = SEG_TILE / longest
    elif longest > SEG_MAX_SIDE:
        scale = SEG_MAX_SIDE / longest
    else:
        scale = 1.0
    if scale != 1.0:
        image = image.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)
    return image


def _tile_starts(length):
    if length <= SEG_TILE:
        return [0], SEG_TILE
    n = int(np.ceil((length - SEG_TILE) / SEG_STRIDE))
    return [i * SEG_STRIDE for i in range(n + 1)], SEG_TILE + n * SEG_STRIDE


@torch.no_grad()
def predict_segmentation(image, selected, model_dir):
    """Sliding-window inference. Averages softmax over the selected models.
    Returns dict(mask, confidence, class_names, class_colors) or None."""
    loaded = [load_seg_model(n, model_dir) for n in selected]
    loaded = [l for l in loaded if l is not None]
    if not loaded:
        return None

    arr = np.asarray(image.convert("RGB"))
    H, W = arr.shape[:2]
    ys, Hp = _tile_starts(H)
    xs, Wp = _tile_starts(W)
    padded = cv2.copyMakeBorder(arr, 0, Hp - H, 0, Wp - W, cv2.BORDER_REFLECT_101)
    norm = ((padded.astype(np.float32) / 255.0 - SEG_MEAN) / SEG_STD).transpose(2, 0, 1)

    meta = loaded[0][1]
    C = meta["num_classes"]
    acc = np.zeros((C, Hp, Wp), dtype=np.float32)
    cnt = np.zeros((Hp, Wp), dtype=np.float32)

    windows = [(y, x) for y in ys for x in xs]
    T = SEG_TILE
    for i in range(0, len(windows), 4):
        chunk = windows[i:i + 4]
        batch = torch.from_numpy(
            np.stack([norm[:, y:y + T, x:x + T] for y, x in chunk])
        ).to(device)
        probs = None
        for model, _ in loaded:
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                logits = model(batch)
            p = torch.softmax(logits.float(), dim=1)
            probs = p if probs is None else probs + p
        probs = (probs / len(loaded)).cpu().numpy()
        for (y, x), p in zip(chunk, probs):
            acc[:, y:y + T, x:x + T] += p
            cnt[y:y + T, x:x + T] += 1

    acc = (acc / np.maximum(cnt, 1))[:, :H, :W]
    return {
        "mask": acc.argmax(0).astype(np.uint8),
        "confidence": acc.max(0),
        "class_names": meta["class_names"],
        "class_colors": meta["class_colors"],
    }


def colorize_mask(mask, colors):
    return colors[mask]


def overlay_mask(image_np, mask, colors, alpha):
    out = image_np.astype(np.float32).copy()
    fg = mask > 0                                   # background stays untouched
    out[fg] = (1 - alpha) * out[fg] + alpha * colors[mask][fg]
    return out.clip(0, 255).astype(np.uint8)


def count_regions(mask, cls, min_pixels=40):
    """Number of separate connected regions of one class (tiny specks are ignored)."""
    binary = (mask == cls).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    return int(sum(1 for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= min_pixels))


def seg_bar_html(label, pct, rgb):
    color = f"rgb({int(rgb[0])},{int(rgb[1])},{int(rgb[2])})"
    return f"""
    <div class="bar-row">
      <div class="bar-label"><span>{label}</span><span>{pct:.2f}%</span></div>
      <div class="bar-track"><div class="bar-fill" style="width:{max(pct, 0.8):.2f}%;background:{color}"></div></div>
    </div>"""


def render_seg_result(res):
    mask, names, colors = res["mask"], res["class_names"], res["class_colors"]
    shares = np.bincount(mask.flatten(), minlength=len(names)) / mask.size * 100
    order = np.argsort(-shares)

    # ---- legend + area share per class
    bars = "".join(seg_bar_html(pretty(names[i]), shares[i], colors[i]) for i in order)
    chips = "".join(
        f'<span class="seg-chip" style="background:rgb({int(colors[i][0])},{int(colors[i][1])},{int(colors[i][2])})">'
        f'{pretty(names[i])}</span>'
        for i in range(len(names))
    )
    st.markdown(
        f'<div class="card"><h3>★ WHAT THE AI FOUND (% OF PIXELS)</h3>{chips}<div style="height:8px"></div>{bars}</div>',
        unsafe_allow_html=True,
    )

    # ---- short scene summary (foreground classes only)
    fg = [i for i in order if i != 0 and shares[i] >= 0.5]
    if fg:
        parts = [f"<b>{pretty(names[i])}</b> ({shares[i]:.1f}%)" for i in fg]
        summary = "Detected: " + ", ".join(parts) + "."
    else:
        summary = "No building, woodland, water or road was detected: the scene is mostly open land."
    extra = ""
    if "building" in names:
        b = names.index("building")
        if shares[b] >= 0.1:
            extra = (f' About <b>{count_regions(mask, b)}</b> separate building regions '
                     f'(touching buildings can merge into one).')
    st.markdown(f'<div class="warn">🗺️ {summary}{extra}</div>', unsafe_allow_html=True)

    # ---- fun fact for the largest detected foreground class (or background)
    top_cls = names[fg[0]] if fg else names[0]
    if top_cls in SEG_FACTS:
        st.markdown(
            f'<div class="fact"><b>★ FUN FACT</b><br>{SEG_FACTS[top_cls][0]} '
            f'<b>{pretty(top_cls)}:</b> {SEG_FACTS[top_cls][1]}</div>',
            unsafe_allow_html=True,
        )


def segmentation_page():
    if smp is None:
        st.markdown('<div class="warn">segmentation_models_pytorch is not installed. '
                    'Run: <b>pip install segmentation-models-pytorch</b></div>', unsafe_allow_html=True)
        return

    available = [m for m in SEG_MODEL_NAMES
                 if os.path.exists(os.path.join(SEG_MODEL_DIR, f"{m}_best_seg.pth"))]
    if not available:
        st.markdown(
            f'<div class="warn">No segmentation checkpoints found in: <b>{SEG_MODEL_DIR}</b><br>'
            f'Run geoscene_ai_segmentation_training first.</div>', unsafe_allow_html=True)
        return

    options = available + (["ensemble"] if len(available) > 1 else [])
    default_idx = options.index("deeplabv3plus_resnet50") if "deeplabv3plus_resnet50" in options else 0
    if st.session_state.get("seg_model_choice") not in options:
        st.session_state["seg_model_choice"] = options[default_idx]

    st.markdown('<div class="pixel" style="color:var(--yellow);font-size:0.85rem;'
                'text-shadow:2px 2px 0 var(--ink);margin:6px 0 10px 0;">★ CHOOSE SEGMENTATION MODEL</div>',
                unsafe_allow_html=True)
    cols = st.columns(len(options))
    for col, opt in zip(cols, options):
        with col:
            is_sel = (st.session_state["seg_model_choice"] == opt)
            label = ("★ " if is_sel else "") + SEG_LABELS.get(opt, opt)
            if st.button(label, key=f"pick_seg_{opt}",
                         type="primary" if is_sel else "secondary", use_container_width=True):
                st.session_state["seg_model_choice"] = opt
                st.rerun()
    choice = st.session_state["seg_model_choice"]
    selected = available if choice == "ensemble" else [choice]

    if choice != "ensemble":
        loaded = load_seg_model(choice, SEG_MODEL_DIR)
        if loaded is not None and loaded[1].get("best_val_miou") is not None:
            m = loaded[1]
            st.markdown(
                f'<span class="chip">val mIoU: {m["best_val_miou"]:.3f}</span>'
                f'<span class="chip">val pixel acc: {m["best_val_pixel_acc"]:.3f}</span>',
                unsafe_allow_html=True)

    uploaded = st.file_uploader(
        "Drop an aerial / satellite image here (JPG / PNG / TIF)",
        type=["jpg", "jpeg", "png", "tif", "tiff", "bmp", "webp"],
        key="seg_upload",
    )

    if uploaded is None:
        st.markdown(
            '<div class="card"><h3>★ HOW TO PLAY</h3>'
            '<span class="chip">1. Upload an aerial image</span>'
            '<span class="chip">2. Pick a model</span>'
            '<span class="chip">3. See every pixel colored by the AI</span>'
            '</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="warn">ℹ️ Trained on LandCover.ai (RGB aerial photos of rural areas, 25-50 cm per pixel). '
            'It finds <b>buildings, woodland, water and roads</b>; everything else is background. '
            'Results on very different imagery may be weaker.</div>', unsafe_allow_html=True)
        return

    original = Image.open(io.BytesIO(uploaded.getvalue())).convert("RGB")
    key = f"{uploaded.name}-{uploaded.size}-{choice}"

    col_img, col_res = st.columns([1, 1.4], gap="large")
    with col_img:
        st.image(original, caption=f"{uploaded.name} ({original.size[0]}x{original.size[1]})",
                 use_container_width=True)
        go = st.button("★ SEGMENT IMAGE", use_container_width=True)

    if go:
        work = prepare_seg_image(original)
        with st.spinner("Coloring the map..."):
            res = predict_segmentation(work, selected, SEG_MODEL_DIR)
        st.session_state["seg_result"] = {"key": key, "res": res, "image": np.asarray(work)}

    result = st.session_state.get("seg_result")
    has_result = result is not None and result["key"] == key

    with col_res:
        if not has_result:
            st.markdown('<div class="card"><h3>★ READY</h3>'
                        'Press <b>SEGMENT IMAGE</b> to color every object in the image.</div>',
                        unsafe_allow_html=True)
        elif result["res"] is None:
            st.error("Could not load the selected model.")
        else:
            view = st.radio("View", ["Overlay", "Mask only", "Original"], horizontal=True, key="seg_view")
            alpha = st.slider("Overlay strength", 10, 90, 55, key="seg_alpha") / 100.0
            res, img_np = result["res"], result["image"]
            if view == "Overlay":
                shown = overlay_mask(img_np, res["mask"], res["class_colors"], alpha)
            elif view == "Mask only":
                shown = colorize_mask(res["mask"], res["class_colors"])
            else:
                shown = img_np
            st.image(shown, caption=view, use_container_width=True)

    if has_result and result["res"] is not None:
        render_seg_result(result["res"])

        mask_png = io.BytesIO()
        Image.fromarray(colorize_mask(result["res"]["mask"], result["res"]["class_colors"])).save(mask_png, format="PNG")
        st.download_button("★ DOWNLOAD MASK (PNG)", data=mask_png.getvalue(),
                           file_name=f"{os.path.splitext(uploaded.name)[0]}_segmentation.png",
                           mime="image/png")


SEG_EXTRA_CSS = """
<style>
/* Mode picker (Classification / Segmentation) */
[class*="st-key-mode_"] button {
  background: var(--panel) !important; color: var(--yellow) !important;
  border: 4px solid var(--yellow) !important; box-shadow: 0 5px 0 var(--ink) !important;
  font-size: 0.8rem !important; min-height: 3.6rem !important;
}
[class*="st-key-mode_"] button:hover { background: #24407a !important; color: #ffe27a !important; }
[class*="st-key-mode_"] button[kind="primary"],
[class*="st-key-mode_"] button[data-testid="stBaseButton-primary"] {
  background: linear-gradient(180deg, #ffe27a, var(--yellow)) !important;
  color: var(--ink) !important; border: 4px solid var(--ink) !important;
}
/* Segmentation legend chips (colored by class) */
.seg-chip {
  display: inline-block; color: #fff; text-shadow: 1px 1px 0 var(--ink);
  border: 3px solid var(--ink); border-radius: 999px;
  padding: 4px 12px; margin: 3px 6px 3px 0; font-weight: 700; font-size: 0.9rem;
}
</style>
"""


st.markdown(SEG_EXTRA_CSS, unsafe_allow_html=True)

# ==========================================================
# Title + page
# ==========================================================
st.markdown(
    """
<div class="title-wrap">
  <div class="pixel-title"><span class="star">★</span> GEOSCENE AI <span class="star">★</span></div>
  <div class="sub">Upload an aerial image and let the AI color every object in it</div>
</div>
""",
    unsafe_allow_html=True,
)

segmentation_page()

st.markdown(
    '<p style="text-align:center;opacity:.7;margin-top:30px;">'
    '<span class="star">★</span> GeoScene AI &middot; '
    'Segmentation: LandCover.ai &middot; U-Net / DeepLabV3+ <span class="star">★</span></p>',
    unsafe_allow_html=True,
)
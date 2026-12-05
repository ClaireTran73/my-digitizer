"""Plot Digitizer - a Streamlit web app for extracting x-y data from images of graphs.

Run locally:   streamlit run app.py
"""
import csv
import io
import math

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont, ImageOps
from streamlit_image_coordinates import streamlit_image_coordinates

st.set_page_config(page_title="Plot Digitizer", page_icon="📈", layout="wide")

PALETTE = ["#e6194B", "#3cb44b", "#4363d8", "#f58231", "#911eb4",
           "#42d4f4", "#f032e6", "#9A6324", "#008080", "#808000"]
MAX_DIM = 4000
CAL_KEYS = ["origin", "xpt", "ypt"]
CAL_LABEL = {"origin": "O", "xpt": "X", "ypt": "Y"}


# ----------------------------------------------------------------------------
# State helpers
# ----------------------------------------------------------------------------
def add_dataset():
    ss = st.session_state
    i = ss.next_id
    ss.next_id += 1
    ss.datasets.append({"id": i, "name": f"Dataset {i}",
                        "color": PALETTE[ss.color_idx % len(PALETTE)], "points": []})
    ss.color_idx += 1
    ss.active_id = i
    ss.ver += 1


def init_state():
    ss = st.session_state
    if "datasets" not in ss:
        ss.datasets = []
        ss.next_id = 1
        ss.color_idx = 0
        ss.active_id = None
        ss.cal = {}            # calibration pixel positions (original image coords)
        ss.ver = 0             # bumps whenever points change (resets the table editor)
        ss.last_click = None
        ss.view_sig = None
        ss.base_img = None
        ss.img_sig = None
        add_dataset()


def active_dataset():
    ss = st.session_state
    for d in ss.datasets:
        if d["id"] == ss.active_id:
            return d
    ss.active_id = ss.datasets[0]["id"]
    return ss.datasets[0]


def cb_add():
    add_dataset()


def cb_delete():
    ss = st.session_state
    ss.datasets = [d for d in ss.datasets if d["id"] != ss.active_id]
    if not ss.datasets:
        add_dataset()
    else:
        ss.active_id = ss.datasets[-1]["id"]
    ss.ver += 1


def cb_clear():
    active_dataset()["points"] = []
    st.session_state.ver += 1


def cb_undo():
    ss = st.session_state
    if 0 < len(ss.cal) < 3:                       # still calibrating -> undo calibration click
        for k in reversed(CAL_KEYS):
            if k in ss.cal:
                del ss.cal[k]
                break
    else:
        ds = active_dataset()
        if ds["points"]:
            ds["points"].pop()
    ss.ver += 1


def cb_redo_cal():
    st.session_state.cal = {}
    st.session_state.ver += 1


def cb_rename():
    ss = st.session_state
    name = ss.get(f"name_{ss.active_id}", "").strip()
    if name:
        active_dataset()["name"] = name


# ----------------------------------------------------------------------------
# Image loading
# ----------------------------------------------------------------------------
def load_image(uploaded):
    img = Image.open(uploaded)
    try:
        img.seek(0)                                # first frame of GIF / multipage TIFF
    except Exception:
        pass
    img = ImageOps.exif_transpose(img)
    if img.mode in ("I;16", "I;16L", "I;16B", "I", "F"):
        arr = np.asarray(img).astype(np.float64)
        lo, hi = arr.min(), arr.max()
        arr = (arr - lo) / (hi - lo) * 255 if hi > lo else np.zeros_like(arr)
        img = Image.fromarray(arr.astype(np.uint8))
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, rgba)
    img = img.convert("RGB")                       # greyscale and colour both end up as RGB
    if max(img.size) > MAX_DIM:
        img.thumbnail((MAX_DIM, MAX_DIM), Image.LANCZOS)
    return img


# ----------------------------------------------------------------------------
# Calibration maths (handles linear/log axes and rotated / skewed scans)
# ----------------------------------------------------------------------------
def build_transform(cal, vals, xlog, ylog):
    """Return ((to_data, to_pixel), None) or (None, error_message)."""
    if len(cal) < 3:
        return None, None
    X0, Y0, X1, Y1 = vals
    if xlog and (X0 <= 0 or X1 <= 0):
        return None, "Log x-axis: both x calibration values must be greater than 0."
    if ylog and (Y0 <= 0 or Y1 <= 0):
        return None, "Log y-axis: both y calibration values must be greater than 0."
    if X0 == X1:
        return None, "The two x calibration values must be different."
    if Y0 == Y1:
        return None, "The two y calibration values must be different."

    o = np.array(cal["origin"], float)
    a = np.array(cal["xpt"], float) - o
    b = np.array(cal["ypt"], float) - o
    M = np.column_stack([a, b])
    if abs(np.linalg.det(M)) <= 1e-3 * np.linalg.norm(a) * np.linalg.norm(b):
        return None, ("The three calibration points are (nearly) in a line. "
                      "Click 'Redo calibration' and pick the origin, an x-axis point and a y-axis point.")

    fx = math.log10 if xlog else (lambda v: v)
    fy = math.log10 if ylog else (lambda v: v)

    def to_data(p):
        u, v = np.linalg.solve(M, np.asarray(p, float) - o)
        xv = fx(X0) + u * (fx(X1) - fx(X0))
        yv = fy(Y0) + v * (fy(Y1) - fy(Y0))
        return (10 ** xv if xlog else xv), (10 ** yv if ylog else yv)

    def to_pixel(x, y):
        u = (fx(x) - fx(X0)) / (fx(X1) - fx(X0))
        v = (fy(y) - fy(Y0)) / (fy(Y1) - fy(Y0))
        p = o + M @ np.array([u, v])
        return float(p[0]), float(p[1])

    return (to_data, to_pixel), None


# ----------------------------------------------------------------------------
# Rendering
# ----------------------------------------------------------------------------
def get_font():
    try:
        return ImageFont.load_default(size=16)
    except Exception:
        return ImageFont.load_default()


def render_view(img, cal, datasets, zoom, pan_x, pan_y, disp_w):
    W, H = img.size
    cw = max(1, int(round(W / zoom)))
    ch = max(1, int(round(H / zoom)))
    x0 = int(round(min(max(pan_x / 100 * W - cw / 2, 0), W - cw)))
    y0 = int(round(min(max(pan_y / 100 * H - ch / 2, 0), H - ch)))
    crop = img.crop((x0, y0, x0 + cw, y0 + ch))
    scale = disp_w / cw
    view = crop.resize((disp_w, max(1, int(round(ch * scale)))), Image.LANCZOS)
    draw = ImageDraw.Draw(view)
    font = get_font()

    def tv(p):
        return (p[0] - x0) * scale, (p[1] - y0) * scale

    for d in datasets:
        for p in d["points"]:
            x, y = tv(p)
            draw.ellipse([x - 6, y - 6, x + 6, y + 6], fill=d["color"], outline="black", width=1)
    for k in CAL_KEYS:
        if k in cal:
            x, y = tv(cal[k])
            draw.line([x - 12, y, x + 12, y], fill=(255, 0, 255), width=2)
            draw.line([x, y - 12, x, y + 12], fill=(255, 0, 255), width=2)
            draw.text((x + 8, y - 24), CAL_LABEL[k], fill=(255, 0, 255), font=font)
    return view, (x0, y0, cw, ch)


# ----------------------------------------------------------------------------
# Main app
# ----------------------------------------------------------------------------
init_state()
ss = st.session_state

st.title("📈 Plot Digitizer")

with st.sidebar:
    st.header("1. Image")
    uploaded = st.file_uploader("Upload a plot image",
                                type=["png", "jpg", "jpeg", "gif", "tif", "tiff"])
    quarter = 0
    fine = 0.0
    if uploaded is not None:
        with st.expander("Straighten scan (optional)"):
            st.caption("Calibration already compensates for rotation, but you can straighten "
                       "the image here for easier clicking. Changing this clears all clicks.")
            quarter = st.selectbox("Rotate (counter-clockwise)", [0, 90, 180, 270],
                                   format_func=lambda v: f"{v}°")
            fine = st.slider("Fine rotation (degrees)", -45.0, 45.0, 0.0, 0.1)

if uploaded is None:
    st.info("👈 Upload a plot image in the sidebar to get started.")
    st.markdown(
        "**How it works**\n"
        "1. Upload an image of a graph (PNG, JPG, GIF, TIFF).\n"
        "2. Set axis labels and linear/log scales.\n"
        "3. Type the known values of three reference points, then click them on the image: "
        "the **origin**, a point on the **x-axis**, and a point on the **y-axis**.\n"
        "4. Click along each curve to digitize it. Add more datasets for more curves.\n"
        "5. Edit values in the table if needed and download the CSV."
    )
    st.stop()

sig = f"{uploaded.name}-{uploaded.size}"
if ss.img_sig != sig:
    ss.base_img = load_image(uploaded)
    ss.img_sig = sig
base = ss.base_img
ang = (quarter + fine) % 360
img = base.rotate(ang, expand=True, resample=Image.BICUBIC, fillcolor=(255, 255, 255)) if ang else base

view_sig = (sig, quarter, fine)
if ss.view_sig != view_sig:                       # new image or rotation -> pixel coords invalid
    ss.cal = {}
    for d in ss.datasets:
        d["points"] = []
    ss.ver += 1
    ss.view_sig = view_sig

with st.sidebar:
    st.header("2. Axes")
    xlabel = st.text_input("X-axis label", value="x")
    ylabel = st.text_input("Y-axis label", value="y")
    c1, c2 = st.columns(2)
    xlog = c1.selectbox("X scale", ["Linear", "Log"]) == "Log"
    ylog = c2.selectbox("Y scale", ["Linear", "Log"]) == "Log"

    st.header("3. Calibration")
    st.caption("Enter the true values of three reference points, then click them on the image "
               "in this order: **origin → x-axis point → y-axis point**. "
               "The x-axis point shares the origin's y value; the y-axis point shares its x value.")
    c1, c2 = st.columns(2)
    X0 = c1.number_input("Origin x", value=0.0, format="%g")
    Y0 = c2.number_input("Origin y", value=0.0, format="%g")
    X1 = c1.number_input("X-axis point: x", value=1.0, format="%g")
    Y1 = c2.number_input("Y-axis point: y", value=1.0, format="%g")
    st.button("Redo calibration", on_click=cb_redo_cal, use_container_width=True)

    st.header("4. Datasets")
    st.selectbox(
        "Active dataset", [d["id"] for d in ss.datasets], key="active_id",
        format_func=lambda i: next(f"{d['name']} ({len(d['points'])} pts)"
                                   for d in ss.datasets if d["id"] == i))
    ds = active_dataset()
    st.text_input("Dataset name", value=ds["name"], key=f"name_{ds['id']}", on_change=cb_rename)
    st.markdown(f"Marker colour: <span style='color:{ds['color']};font-size:1.4em'>●</span>",
                unsafe_allow_html=True)
    b1, b2 = st.columns(2)
    b1.button("➕ New dataset", on_click=cb_add, use_container_width=True)
    b2.button("🗑 Delete dataset", on_click=cb_delete, use_container_width=True)
    b3, b4 = st.columns(2)
    b3.button("↩ Undo last point", on_click=cb_undo, use_container_width=True)
    b4.button("Clear points", on_click=cb_clear, use_container_width=True)

    st.header("5. View / zoom")
    disp_w = st.slider("Image display width (px)", 500, 1400, 900, 50)
    zoom = st.slider("Zoom", 1.0, 12.0, 1.0, 0.5)
    pan_x = st.slider("Pan left ↔ right (%)", 0, 100, 50, disabled=zoom == 1.0)
    pan_y = st.slider("Pan up ↕ down (%)", 0, 100, 50, disabled=zoom == 1.0)

ds = active_dataset()
tf, err = build_transform(ss.cal, (X0, Y0, X1, Y1), xlog, ylog)

# --- status banner -----------------------------------------------------------
step = next((k for k in CAL_KEYS if k not in ss.cal), None)
if step:
    n = len(ss.cal) + 1
    target = {
        "origin": f"the **origin** (where x = {X0:g}, y = {Y0:g})",
        "xpt": f"a point on the **x-axis** where x = {X1:g}",
        "ypt": f"a point on the **y-axis** where y = {Y1:g}",
    }[step]
    st.info(f"**Calibration {n}/3:** click {target}.")
elif err:
    st.error(err)
else:
    st.success(f"Digitizing **{ds['name']}** - click on the image to add points. "
               "Use zoom in the sidebar for precision.")

# --- image + click capture -----------------------------------------------------
view, (cx0, cy0, cw, ch) = render_view(img, ss.cal, ss.datasets, zoom, pan_x, pan_y, disp_w)
value = streamlit_image_coordinates(view, width=view.width, key=f"click_{abs(hash(view_sig))}")

if value and value.get("unix_time") != ss.last_click:
    ss.last_click = value.get("unix_time")
    ox = cx0 + value["x"] / value["width"] * cw
    oy = cy0 + value["y"] / value["height"] * ch
    if step:
        ss.cal[step] = (ox, oy)
        ss.ver += 1
        st.rerun()
    elif tf:
        ds["points"].append((ox, oy))
        ss.ver += 1
        st.rerun()

# --- editable data table ---------------------------------------------------------
st.subheader(f"Data: {ds['name']}")
if tf:
    to_data, to_pixel = tf
    df = pd.DataFrame([to_data(p) for p in ds["points"]], columns=["x", "y"]).astype(float)
    edited = st.data_editor(
        df, num_rows="dynamic", key=f"tbl_{ds['id']}_{ss.ver}",
        column_config={"x": st.column_config.NumberColumn(xlabel or "x"),
                       "y": st.column_config.NumberColumn(ylabel or "y")})
    same = (df.shape == edited.shape and
            np.allclose(df.to_numpy(float), edited.to_numpy(float),
                        rtol=1e-6, atol=1e-12, equal_nan=True))
    if not same:                                   # user edited the table -> update the marks
        new_pts, skipped = [], 0
        for x, y in edited.itertuples(index=False):
            if pd.isna(x) or pd.isna(y):
                continue
            try:
                new_pts.append(to_pixel(float(x), float(y)))
            except (ValueError, ZeroDivisionError):
                skipped += 1
        if skipped:
            st.toast(f"Skipped {skipped} row(s) with invalid values (log axes need values > 0).")
        ds["points"] = new_pts
        ss.ver += 1
        st.rerun()
else:
    st.caption("Finish calibration to see and edit the data table.")

# --- CSV export ---------------------------------------------------------------------
st.subheader("Export")
if tf:
    to_data, _ = tf
    cols = [[to_data(p) for p in d["points"]] for d in ss.datasets]
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow([v for d in ss.datasets for v in (d["name"], "")])
    w.writerow([v for _ in ss.datasets for v in (xlabel, ylabel)])
    for r in range(max((len(c) for c in cols), default=0)):
        row = []
        for c in cols:
            row += [f"{c[r][0]:.8g}", f"{c[r][1]:.8g}"] if r < len(c) else ["", ""]
        w.writerow(row)
    csv_text = buf.getvalue()
    st.download_button("⬇ Download CSV", csv_text, file_name="digitized_data.csv",
                       mime="text/csv", type="primary")
    with st.expander("Preview CSV"):
        st.code(csv_text, language="text")
else:
    st.caption("Finish calibration to enable CSV download.")

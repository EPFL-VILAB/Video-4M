"""
Inline display helpers for the Video-4M notebooks: encoding generated/decoded
video arrays into browser-playable mp4s, tiling their frames into static
contact-sheet images, and laying either out (alongside text modalities like
caption/transcription) as grids in notebook cell output.

Kept separate from pipeline.py, which is inference-only and has no display
concerns of its own.
"""
import os
import html
import base64
import math
import uuid

import imageio
import numpy as np
from decord import VideoReader, cpu
from IPython.display import HTML, Markdown, Video, display

from notebooks import pipeline

OUTPUT_DIR = "notebook_outputs"

# Animated-image format used for every github_safe (<img>-based) output.
#   "apng" -> lossless TRUECOLOUR, mime image/png. Safest on github.com, since
#             an APNG is a plain PNG as far as any sanitiser is concerned.
#   "webp" -> near-lossless truecolour, ~4x smaller than APNG. Verify once that
#             your viewer renders data:image/webp before switching globally.
#   "gif"  -> legacy. ONLY 256 colours TOTAL per image, so a composited grid
#             forces every modality to share one palette and smooth modalities
#             (depth, surface normals, optical flow) visibly band. Kept only as
#             a fallback.
ANIM_FORMAT = "apng"

_ANIM_EXT = {"apng": "png", "webp": "webp", "gif": "gif"}


def load_raw_video_frames(video_path):
    """Reads every frame of a raw video file as a [T, H, W, 3] uint8 array
    -- for displaying a pre-rendered reference clip alongside generated
    videos, not for feeding into the model (see pipeline.tokenize_raw_video
    for that).
    """
    vr = VideoReader(str(video_path), ctx=cpu())
    return pipeline.decord_frames_to_numpy(vr.get_batch(range(len(vr))))


def _save_browser_compatible_mp4(video_array, path, fps=None):
    """Same encoding pipeline.save_video_with_imageio uses, but pinned to
    libx264 / yuv420p / baseline profile + faststart. imageio's plain
    defaults aren't guaranteed to produce a file every browser can decode
    inline -- that's what makes an embedded video show a player with
    controls but no playable frame.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with imageio.get_writer(
        path, fps=fps or pipeline.FPS, codec="libx264", pixelformat="yuv420p",
        output_params=["-profile:v", "baseline", "-level", "3.0", "-movflags", "+faststart"],
    ) as writer:
        for frame in video_array:
            writer.append_data(frame)


# --- truecolour animated-image encoding --------------------------------------
def _frames_to_anim_bytes(frames, fps, fmt=None):
    """Encodes a frame sequence as ONE animated image, returning (bytes, mime).

    This is what keeps github_safe output both synced AND clean. A single
    image is synced by construction (one clock, nothing to drift), but a GIF
    carries only a 256-colour palette for the WHOLE image -- so once several
    modalities are composited together, the smooth ones (depth, surface
    normals, optical flow) get a handful of palette slots each and band badly.
    APNG and WebP are truecolour, so there is no palette to share, and both
    are still a plain <img>, which github.com renders while it strips
    <video>/<script>.

    Measured on a 5-cell composited grid (17 frames): a normal-map cell with
    16188 distinct colours survives as 115 colours through imageio's GIF,
    16188 through APNG (bit-exact) and 12912 through WebP -- with WebP also
    ~2.5x SMALLER than the GIF.
    """
    from PIL import Image
    import io

    fmt = (fmt or ANIM_FORMAT).lower()
    ims = [Image.fromarray(np.asarray(f).astype("uint8")).convert("RGB") for f in frames]
    buf = io.BytesIO()
    duration = int(round(1000.0 / float(fps)))

    if fmt == "webp":
        ims[0].save(buf, format="WEBP", save_all=True, append_images=ims[1:],
                    loop=0, duration=duration, quality=90, method=4)
        return buf.getvalue(), "image/webp"

    if fmt == "gif":
        # Adaptive palette + no dithering is the least-bad GIF we can do; it is
        # still capped at 256 colours for the entire image.
        pal = [im.quantize(colors=256, method=Image.FASTOCTREE, dither=Image.NONE)
               for im in ims]
        pal[0].save(buf, format="GIF", save_all=True, append_images=pal[1:],
                    loop=0, duration=duration, disposal=2)
        return buf.getvalue(), "image/gif"

    # Default: APNG -- lossless truecolour, served as an ordinary image/png.
    ims[0].save(buf, format="PNG", save_all=True, append_images=ims[1:],
                loop=0, duration=duration, disposal=0, blend=0)
    return buf.getvalue(), "image/png"


def _anim_html(video_array, name, width, fps=None, fmt=None):
    """Animated-image counterpart of _video_html: renders as an <img> data URI,
    which GitHub's notebook viewer keeps (unlike <video>/<script>, which it
    strips). Truecolour by default (APNG), so smooth modalities do not band
    the way they do in a 256-colour GIF. Separate <img>s still loop on their
    own internal clocks -- for cross-cell sync the whole grid has to be
    composited into a single image (see _composited_grid_anim).
    """
    fmt = (fmt or ANIM_FORMAT).lower()
    path = os.path.join(OUTPUT_DIR, f"{name}.{_ANIM_EXT.get(fmt, 'png')}")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    data, mime = _frames_to_anim_bytes(list(video_array), fps or pipeline.FPS, fmt)
    with open(path, "wb") as fh:
        fh.write(data)
    b64 = base64.b64encode(data).decode("ascii")
    return f"<img src='data:{mime};base64,{b64}' width='{width}'>"


# Backwards-compatible alias: older cells may still call _gif_html by name.
def _gif_html(video_array, name, width, fps=None):
    """Deprecated name for _anim_html, kept so existing calls keep working.
    Note this no longer emits a GIF by default -- see ANIM_FORMAT.
    """
    return _anim_html(video_array, name, width, fps=fps)


def _cell_html_static(label, value, width):
    """github_safe counterpart of _cell_html: emits a looping animated <img>
    for videos instead of a <video> tag, leaving text cells unchanged.
    """
    safe_name = "".join(c if c.isalnum() else "_" for c in label)
    if isinstance(value, str):
        text = html.escape(value) or "&nbsp;"
        body = (
            f"<div style='box-sizing:border-box;width:{width}px;height:{width}px;overflow:auto;"
            f"border:1px solid #8884;border-radius:8px;padding:8px;font-size:12px'>{text}</div>"
        )
    else:
        body = _anim_html(value, safe_name, width)
    caption = f"<div style='text-align:center;font-size:15px;margin-top:6px'>{html.escape(pipeline.pretty_label(label))}</div>"
    return f"<div style='width:{width}px'>{body}{caption}</div>"


def _video_html(video_array, name, width):
    """No autoplay here -- each <video>'s data becomes ready at a slightly
    different time, so letting them autoplay independently makes side-by-side
    videos visibly start at different moments. show_video()/video_grid()
    start playback themselves once every video in the group is ready.
    """
    path = os.path.join(OUTPUT_DIR, f"{name}.mp4")
    _save_browser_compatible_mp4(video_array, path)
    video = Video(path, embed=True, width=width, html_attributes="controls loop muted playsinline")
    return video._repr_html_()


#SEED_BORDER_COLOR = (220, 20, 20)  # red border drawn around each conditioning/seed frame
SEED_BORDER_COLOR = (74, 144, 226)  # blue border drawn around each conditioning/seed frame


def _tile_frames(video_array, cols, gap=4, bg=255, seed_frames=None, border_width=4):
    """Lays out a [T, H, W, 3] video array's frames on a grid, wrapping onto
    a new row every `cols` frames, and returns the result as one [H', W', 3]
    uint8 image -- the static, non-playing counterpart of a video.

    seed_frames, if given, draws a complete border around each of the
    leading `seed_frames` frames -- marking which frames were given as
    conditioning input to the model, as opposed to generated. Adapted from
    the per-frame ax.spines red-highlighting in the conditioning-experiments
    branch's raw-video preview cells (conditioning frame gets all 4 spines
    colored and thickened, the rest have their spines hidden).
    """
    T, H, W, C = video_array.shape
    cols = min(cols, T)
    rows = math.ceil(T / cols)

    def with_border(frame):
        bordered = frame.copy()
        bordered[:border_width, :, :] = SEED_BORDER_COLOR
        bordered[-border_width:, :, :] = SEED_BORDER_COLOR
        bordered[:, :border_width, :] = SEED_BORDER_COLOR
        bordered[:, -border_width:, :] = SEED_BORDER_COLOR
        return bordered

    row_images = []
    for r in range(rows):
        row_frames = []
        for c in range(cols):
            idx = r * cols + c
            if idx >= T:
                frame = np.full((H, W, C), bg, dtype=video_array.dtype)
            else:
                frame = video_array[idx]
                if seed_frames is not None and idx < seed_frames:
                    frame = with_border(frame)
            row_frames.append(frame)
            if c < cols - 1:
                row_frames.append(np.full((H, gap, C), bg, dtype=video_array.dtype))
        row_images.append(np.concatenate(row_frames, axis=1))

    row_width = row_images[0].shape[1]
    vgap = np.full((gap, row_width, C), bg, dtype=video_array.dtype)
    stacked = []
    for i, row in enumerate(row_images):
        stacked.append(row)
        if i < len(row_images) - 1:
            stacked.append(vgap)
    return np.concatenate(stacked, axis=0)


def paint_input_pred_borders(video, n_input, input_color=(74, 144, 226),
                             pred_color=(255, 20, 147), t=4):
    """Returns a copy of `video` ([T,H,W,3] uint8, or a list of frames) with a
    `t`-px border drawn on every frame: input_color (blue) on the first
    `n_input` frames, pred_color (pink) on the remaining (predicted) frames.
    """
    import numpy as np
    frames = video if isinstance(video, (list, tuple)) else [video[i] for i in range(len(video))]
    out = []
    for i, f in enumerate(frames):
        f = np.asarray(f).astype("uint8").copy()
        c = input_color if i < n_input else pred_color
        f[:t, :, :] = c; f[-t:, :, :] = c
        f[:, :t, :] = c; f[:, -t:, :] = c
        out.append(f)
    return np.stack(out)


def _image_html(image_array, name, width):
    """Unlike Video, IPython's Image only emits an <img> tag from
    _repr_html_() when embed=False (i.e. a src="path" URL) -- embedding it
    inline goes through the mimebundle/_repr_png_ machinery instead, which
    display() drives directly and which we can't compose into a larger HTML
    string. So the base64 data URI is built by hand here, matching the
    embed=True mp4s _video_html produces.
    """
    path = os.path.join(OUTPUT_DIR, f"{name}.png")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    imageio.imwrite(path, image_array)
    b64 = base64.b64encode(open(path, "rb").read()).decode("ascii")
    return f"<img src='data:image/png;base64,{b64}' width='{width}'>"


def _sync_autoplay_script(container_id):
    """Waits for every <video> inside #container_id to be ready, then
    starts them all in the same tick -- keeps side-by-side videos in sync
    instead of each one starting whenever its own data happens to be ready.
    """
    return f"""<script>
(function() {{
    const container = document.getElementById("{container_id}");
    if (!container) return;
    const videos = Array.from(container.querySelectorAll("video"));
    if (!videos.length) return;
    let ready = 0;
    function startAll() {{
        videos.forEach(v => {{ v.currentTime = 0; v.play(); }});
    }}
    videos.forEach(v => {{
        if (v.readyState >= 3) {{
            ready++;
        }} else {{
            v.addEventListener("canplay", function onReady() {{
                v.removeEventListener("canplay", onReady);
                ready++;
                if (ready === videos.length) startAll();
            }});
        }}
    }});
    if (ready === videos.length) startAll();
}})();
</script>"""


def _cell_html(label, value, width):
    safe_name = "".join(c if c.isalnum() else "_" for c in label)
    if isinstance(value, str):
        text = html.escape(value) or "&nbsp;"
        body = (
            f"<div style='box-sizing:border-box;width:{width}px;height:{width}px;overflow:auto;"
            f"border:1px solid #8884;border-radius:8px;padding:8px;font-size:12px'>{text}</div>"
        )
    else:
        body = _video_html(value, safe_name, width)
    caption = f"<div style='text-align:center;font-size:15px;margin-top:6px'>{html.escape(pipeline.pretty_label(label))}</div>"
    return f"<div style='width:{width}px'>{body}{caption}</div>"


# --- single-composited-image grid (cross-cell sync that survives GitHub) -----
def _load_pil_font(size):
    from PIL import ImageFont
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except Exception:
        return ImageFont.load_default()


def _pil_text_size(draw, s, font):
    try:
        bb = draw.textbbox((0, 0), s, font=font)
        return bb[2] - bb[0], bb[3] - bb[1]
    except Exception:
        return draw.textsize(s, font=font)


def _composited_grid_anim(items, name, cols=5, width=180, fps=None, gap=16, cap_h=24,
                          fmt=None):
    """Composite an ordered list of (label, value) cells -- value is a
    [T,H,W,3] uint8 video array or a str -- into ONE looping animated <img>,
    wrapping every `cols` cells.

    Why one image: separate animated images each loop on their own internal
    clock and drift apart, with no way to drive them from outside, so N of
    them can never stay synced. Baking the whole grid into a single image
    makes the cells share one clock by construction, which is the only
    cross-cell sync that survives github.com / nbviewer (they render an <img>
    but strip <video> and <script>).

    The image is truecolour (APNG by default, see ANIM_FORMAT). That matters
    here specifically: as a GIF, this composite would have to fit RGB, depth,
    normals, optical flow and the feature-map previews into ONE shared
    256-colour palette, which is what makes smooth modalities band.

    Trade-off: labels/spacing are baked into pixels, so the grid is not
    restylable after the fact and text cells are rendered rather than
    selectable.
    """
    from PIL import Image, ImageDraw
    fps = fps or pipeline.FPS
    fmt = (fmt or ANIM_FORMAT).lower()
    body_font = _load_pil_font(12)
    cap_font = _load_pil_font(13)

    def _render_text_tile(text, box_w, box_h):
        img = Image.new("RGB", (box_w, box_h), (255, 255, 255))
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0, box_w - 1, box_h - 1], outline=(170, 170, 170))
        pad = 8
        max_w = box_w - 2 * pad
        words = (text or "").split()
        lines, cur = [], ""
        for w in words:
            trial = (cur + " " + w).strip()
            if _pil_text_size(d, trial, body_font)[0] <= max_w or not cur:
                cur = trial
            else:
                lines.append(cur); cur = w
        if cur:
            lines.append(cur)
        y = pad
        lh = _pil_text_size(d, "Ag", body_font)[1] + 2
        for ln in lines:
            if y + lh > box_h - pad:
                break
            d.text((pad, y), ln, fill=(0, 0, 0), font=body_font)
            y += lh
        return np.asarray(img)

    def _caption_tile(text, box_w):
        img = Image.new("RGB", (box_w, cap_h), (255, 255, 255))
        d = ImageDraw.Draw(img)
        tw, th = _pil_text_size(d, text, cap_font)
        d.text(((box_w - tw) // 2, max(0, (cap_h - th) // 2)), text, fill=(0, 0, 0), font=cap_font)
        return np.asarray(img)

    def _resize_frame(f, w, h):
        f = np.asarray(f).astype("uint8")
        if f.shape[1] == w and f.shape[0] == h:
            return f
        # LANCZOS keeps smooth modalities (depth / normals) smooth; NEAREST
        # would stair-step their gradients.
        return np.asarray(Image.fromarray(f).resize((w, h), Image.LANCZOS))

    # Per-cell frame getter f(t) -> tile, plus its native length and height.
    cells = []
    T_max = 1
    for label, value in items:
        cap = pipeline.pretty_label(label)
        if isinstance(value, str):
            tile = _render_text_tile(value, width, width)
            cells.append({"label": cap, "get": (lambda tl: (lambda t: tl))(tile), "h": width})
        else:
            v = np.asarray(value)
            Ti, H, W = v.shape[0], v.shape[1], v.shape[2]
            ch = int(round(width * H / float(W)))
            frames = [_resize_frame(v[i], width, ch) for i in range(Ti)]
            cells.append({"label": cap, "get": (lambda fr: (lambda t: fr[t % len(fr)]))(frames), "h": ch})
            T_max = max(T_max, Ti)

    n = len(cells)
    ncols = min(cols, n) if n else 1
    nrows = math.ceil(n / ncols) if n else 1
    row_h = []
    for r in range(nrows):
        hs = [cells[i]["h"] for i in range(r * ncols, min((r + 1) * ncols, n))]
        row_h.append((max(hs) if hs else 0) + cap_h)
    grid_w = ncols * width + (ncols - 1) * gap
    grid_h = sum(row_h) + (nrows - 1) * gap

    def compose(t):
        canvas = np.full((grid_h, grid_w, 3), 255, np.uint8)
        y = 0
        for r in range(nrows):
            for c in range(ncols):
                i = r * ncols + c
                if i >= n:
                    break
                x = c * (width + gap)
                frame = cells[i]["get"](t)
                fh = frame.shape[0]
                canvas[y:y + fh, x:x + width] = frame
                cap = _caption_tile(cells[i]["label"], width)
                canvas[y + (row_h[r] - cap_h):y + row_h[r], x:x + width] = cap
            y += row_h[r] + gap
        return canvas

    path = os.path.join(OUTPUT_DIR, f"{name}.{_ANIM_EXT.get(fmt, 'png')}")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    frames = [compose(t) for t in range(T_max)]
    data, mime = _frames_to_anim_bytes(frames, fps, fmt)
    with open(path, "wb") as fh:
        fh.write(data)
    b64 = base64.b64encode(data).decode("ascii")
    return f"<img src='data:{mime};base64,{b64}' width='{grid_w}'>"


# Backwards-compatible alias for the previous (GIF-only) name.
def _composited_grid_gif(items, name, cols=5, width=180, fps=None, gap=16, cap_h=24):
    """Deprecated name for _composited_grid_anim, kept so existing calls keep
    working. Note this no longer emits a GIF by default -- see ANIM_FORMAT.
    """
    return _composited_grid_anim(items, name, cols=cols, width=width, fps=fps,
                                 gap=gap, cap_h=cap_h)


#def show_video(video_array, name, width=256):
#    """Displays a single [T, H, W, 3] uint8 video array inline."""
#    container_id = f"video-{uuid.uuid4().hex[:8]}"
#    page_html = f"<div id='{container_id}'>{_video_html(video_array, name, width)}</div>"
#    display(HTML(page_html + _sync_autoplay_script(container_id)))

def show_video(video_array, name, width=256, github_safe=False, anim_format=None):
    """Displays a single [T, H, W, 3] uint8 video array inline.

    github_safe=False (default): embedded <video> + JS autostart -- best
    locally, but github.com strips both, so a web viewer sees an empty cell.
    github_safe=True: a looping truecolour animated <img> (APNG by default),
    rendered natively by github.com and nbviewer. anim_format overrides
    ANIM_FORMAT for this call ("apng" | "webp" | "gif").
    """
    container_id = f"video-{uuid.uuid4().hex[:8]}"
    if github_safe:
        display(HTML(f"<div id='{container_id}'>"
                     f"{_anim_html(video_array, name, width, fmt=anim_format)}</div>"))
    else:
        page_html = f"<div id='{container_id}'>{_video_html(video_array, name, width)}</div>"
        display(HTML(page_html + _sync_autoplay_script(container_id)))


def color_legend(items):
    """items: list of (color_rgb, label). Renders small colored swatches + labels."""
    from IPython.display import HTML, display
    parts = ["<div style='display:flex;gap:20px;margin-top:8px;font-size:13px;align-items:center'>"]
    for (r, g, b), label in items:
        parts.append(
            f"<span style='display:inline-flex;align-items:center;gap:6px'>"
            f"<span style='width:16px;height:16px;background:rgb({r},{g},{b});"
            f"border-radius:3px;display:inline-block'></span>{label}</span>"
        )
    parts.append("</div>")
    display(HTML("".join(parts)))


def frame_grid(video_array, name, cols=None, width=130, title=None, seed_frames=None):
    """Displays a single [T, H, W, 3] uint8 video array's frames tiled into
    one static image -- a quick, all-at-once alternative to show_video's
    playing version of the same clip. cols defaults to every frame in a
    single horizontal row; pass it explicitly to wrap onto multiple rows
    instead. seed_frames borders the leading conditioning frames (see
    _tile_frames).
    """
    cols = cols or video_array.shape[0]
    parts = []
    if title:
        parts.append(
            f"<div style='font-size:18px;margin-bottom:10px;color:inherit;"
            f"border-bottom:1px solid #8884;padding-bottom:6px'>{html.escape(title)}</div>"
        )
    tiled = _tile_frames(video_array, cols=cols, seed_frames=seed_frames)
    parts.append(_image_html(tiled, name, cols * width))
    display(HTML("".join(parts)))


def frame_grid_stack(cells, name, width=130, cols=None, title=None, seed_frames=None, highlight_labels=None):
    """Displays an ordered {label: video_array_or_text} mapping as a
    vertical stack of full-size frame_grid filmstrips, one per modality,
    each labeled above it -- unlike a side-by-side grid of small cells,
    every frame stays legible regardless of how many modalities are being
    compared. cols defaults to a single row per modality (see frame_grid).

    seed_frames borders the leading conditioning frames (see _tile_frames).
    Pass a plain int with highlight_labels to apply the same border to a
    set of labels (e.g. the seeded modality's ground truth and generated
    cells, not every modality -- only the seeded one actually had leading
    frames given as input), or a {label: n} dict when different cells were
    seeded with a different number of frames (e.g. comparing a 1-frame vs.
    a 5-frame rollout side by side).
    """
    highlight_labels = highlight_labels or set()
    items = list(cells.items()) if hasattr(cells, "items") else list(cells)
    parts = []
    if title:
        parts.append(
            f"<div style='font-size:18px;margin-bottom:10px;color:inherit;"
            f"border-bottom:1px solid #8884;padding-bottom:6px'>{html.escape(title)}</div>"
        )
    for label, value in items:
        safe_name = f"{name}_{''.join(c if c.isalnum() else '_' for c in label)}"
        parts.append("<div style='margin-bottom:18px'>")
        parts.append(
            f"<div style='font-size:15px;margin-bottom:4px;color:inherit'>{html.escape(pipeline.pretty_label(label))}</div>"
        )
        if isinstance(value, str):
            text = html.escape(value) or "&nbsp;"
            parts.append(
                f"<div style='box-sizing:border-box;max-width:100%;overflow:auto;"
                f"border:1px solid #8884;border-radius:8px;padding:8px;font-size:12px'>{text}</div>"
            )
        else:
            cell_cols = cols or value.shape[0]
            if isinstance(seed_frames, dict):
                cell_seed_frames = seed_frames.get(label)
            else:
                cell_seed_frames = seed_frames if label in highlight_labels else None
            tiled = _tile_frames(value, cols=cell_cols, seed_frames=cell_seed_frames)
            parts.append(_image_html(tiled, safe_name, cell_cols * width))
        parts.append("</div>")
    display(HTML("".join(parts)))


# def video_grid(cells, cols=5, width=180, title=None):
#     """Displays an ordered {label: video_array_or_text} mapping as a grid,
#     wrapping onto a new row every `cols` cells -- videos and text side by
#     side, in insertion order. Every video in the grid starts at the same
#     time (see _sync_autoplay_script).
#     """
#     items = list(cells.items()) if hasattr(cells, "items") else list(cells)
#     max_width = cols * (width + 16) - 16
#     container_id = f"video-grid-{uuid.uuid4().hex[:8]}"
#     parts = []
#     if title:
#         parts.append(
#             f"<div style='font-size:18px;margin-bottom:10px;color:inherit;"
#             f"border-bottom:1px solid #8884;padding-bottom:6px'>{html.escape(title)}</div>"
#         )
#     parts.append(f"<div id='{container_id}' style='display:flex;flex-wrap:wrap;gap:16px;max-width:{max_width}px'>")
#     parts.extend(_cell_html(label, value, width) for label, value in items)
#     parts.append("</div>")
#     parts.append(_sync_autoplay_script(container_id))
#     display(HTML("".join(parts)))

def _scrollable_text_cell_html(label, value, width, height):
    """A text cell as a real HTML box with overflow:auto -- i.e. a scrollbar
    ('slider') once the caption/transcription is taller than the box. Plain
    <img>/<div> + inline style, so it survives github.com (unlike <video> /
    <script>), which is why text can stay scrollable even in github_safe mode.
    """
    text = html.escape(value) or "&nbsp;"
    body = (
        f"<div style='box-sizing:border-box;width:{width}px;height:{height}px;overflow:auto;"
        f"border:1px solid #8884;border-radius:8px;padding:8px;font-size:12px;"
        f"white-space:pre-wrap;text-align:left'>{text}</div>"
    )
    caption = f"<div style='text-align:center;font-size:15px;margin-top:6px'>{html.escape(pipeline.pretty_label(label))}</div>"
    return f"<div style='width:{width}px'>{body}{caption}</div>"


def video_grid(cells, cols=5, width=180, title=None, github_safe=False, text_height=None,
               anim_format=None):
    """Displays an ordered {label: video_array_or_text} mapping as a grid,
    wrapping onto a new row every `cols` cells.

    github_safe=False (default): embedded <video> tags + a JS sync script, so
    all cells start together. Best inline (Jupyter / VS Code); github.com
    strips <video> and <script>, so a web viewer there gets no synced
    playback.

    github_safe=True: the media cells (video arrays) are composited into ONE
    looping truecolour animated <img> (see _composited_grid_anim). Because it
    is a single image, every cell shares one clock and stays perfectly synced
    -- and a single <img> is exactly what github.com / nbviewer do render.
    This is the only mode that stays synced on GitHub. (N separate animated
    images can't: each loops on its own clock with no way to align them.)
    The image is APNG by default, so smooth modalities (depth, normals,
    optical flow) keep their full colour range instead of banding the way
    they do when a composite is squeezed into one 256-colour GIF palette;
    pass anim_format="webp" for a ~4x smaller file, or "gif" for the legacy
    behaviour.

    TEXT cells (caption / transcription) are NOT baked into that image --
    they are rendered as real scrollable HTML boxes in a row ABOVE the media
    grid, so long text keeps its scrollbar ('slider') instead of being
    clipped, and (for chained modalities) the text appears before the media
    that follows it. text_height sets that box's height in px (defaults to
    `width`, i.e. a square like the inline layout).

    Trade-off vs the default mode: media layout is fixed/baked-in and its
    short labels are rendered-not-selectable, and text cells are grouped into
    their own row rather than staying inline among the media. Keep width
    modest and mind GitHub's ~10MB .ipynb render limit.
    """
    items = list(cells.items()) if hasattr(cells, "items") else list(cells)

    if github_safe:
        text_height = text_height or width
        media = [(l, v) for l, v in items if not isinstance(v, str)]
        texts = [(l, v) for l, v in items if isinstance(v, str)]

        parts = []
        if title:
            parts.append(
                f"<div style='font-size:18px;margin-bottom:10px;color:inherit;"
                f"border-bottom:1px solid #8884;padding-bottom:6px'>{html.escape(title)}</div>"
            )
        # Text FIRST -> real scrollable HTML boxes, so long caption /
        # transcription stay scrollable rather than clipped in the image, and
        # (for chained modalities) they appear before the media they feed into.
        if texts:
            row_w = cols * (width + 16) - 16
            parts.append(
                f"<div style='display:flex;flex-wrap:wrap;gap:16px;"
                f"margin-bottom:12px;max-width:{row_w}px'>"
            )
            parts.extend(
                _scrollable_text_cell_html(label, value, width, text_height)
                for label, value in texts
            )
            parts.append("</div>")
        # Media -> one composited, synced, truecolour image, below the text row.
        if media:
            grid_name = f"video_grid_{uuid.uuid4().hex[:8]}"
            parts.append(_composited_grid_anim(media, grid_name, cols=cols, width=width,
                                               fmt=anim_format))
        display(HTML("".join(parts)))
        return

    max_width = cols * (width + 16) - 16
    container_id = f"video-grid-{uuid.uuid4().hex[:8]}"
    parts = []
    if title:
        parts.append(
            f"<div style='font-size:18px;margin-bottom:10px;color:inherit;"
            f"border-bottom:1px solid #8884;padding-bottom:6px'>{html.escape(title)}</div>"
        )
    parts.append(f"<div id='{container_id}' style='display:flex;flex-wrap:wrap;gap:16px;max-width:{max_width}px'>")
    parts.extend(_cell_html(label, value, width) for label, value in items)
    parts.append("</div>")
    parts.append(_sync_autoplay_script(container_id))
    display(HTML("".join(parts)))


def show_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in rows]
    display(Markdown("\n".join(lines)))
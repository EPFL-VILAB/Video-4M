"""display_past.py -- display helper for the past-prediction experiments.

Layout produced by show_past_experiment():

    === GT reference (shown once) ===
      <mod> GT     [last X frames pink-bordered]      (omitted if mod == rgb)
      RGB GT       [last X frames pink-bordered if mod == rgb]

    seed = 7
      <mod> pred   [last X frames pink-bordered]
      RGB pred                                        (omitted if mod == rgb)
    seed = 8
      ...

If the seed modality IS rgb, each block is a single row (no duplicate rgb row).
Under the pink-bordered strip a small caption reads "X last input frames".
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import imageio as _imageio

import base64 as _base64
import io as _io
import uuid as _uuid
import html as _html

PINK = "#00c853" #color is green here

# Animated-image format used for the github_safe (<img>-based) output of
# show_past_experiment_video.
#   "apng" -> lossless TRUECOLOUR, mime image/png. Safest on github.com, since
#             an APNG is a plain PNG as far as any sanitiser is concerned.
#   "webp" -> near-lossless truecolour, ~4x smaller than APNG. Verify once that
#             your viewer renders data:image/webp before switching globally.
#   "gif"  -> legacy. ONLY 256 colours TOTAL per image, so a composited grid
#             forces every modality to share one palette and smooth modalities
#             (depth, surface normals, optical flow) visibly band.
ANIM_FORMAT = "apng"


def _frames_to_anim_bytes(frames, fps, fmt=None):
    """Encodes a frame sequence as ONE animated image, returning (bytes, mime).

    This is what keeps the composited output both synced AND clean. A single
    image is synced by construction (one clock, nothing to drift), but a GIF
    carries only a 256-colour palette for the WHOLE image -- so once several
    seeds/modalities are composited together, the smooth ones (depth, surface
    normals, optical flow) get a handful of palette slots each and band badly.
    APNG and WebP are truecolour, so there is no palette to share, and both
    are still a plain <img>, which github.com renders while it strips
    <video>/<script>.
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


def _as_frames(video):
    if isinstance(video, (list, tuple)):
        return [np.asarray(f) for f in video]
    v = np.asarray(video)
    return [v[i] for i in range(v.shape[0])]


def _label(mod):
    #return {"rgb": "RGB", "depth": "Depth", "det": "Det"}.get(mod, mod.capitalize())
    return {"rgb": "RGB", "depth": "Depth", "det": "Bboxes",
        "normal": "Normal", "opticalflow": "Optical flow"}.get(mod, mod.capitalize())


def _draw_row(fig, gs, r, frames, label, n_frames, input_cols, caption=None):
    """One strip of frames + left label; pink-border the input_cols; optional
    small caption centered under the bordered region."""
    ax_lbl = fig.add_subplot(gs[r, 0])
    ax_lbl.axis("off")
    ax_lbl.text(1.0, 0.5, label, ha="right", va="center", fontsize=10)
    for col in range(n_frames):
        ax = fig.add_subplot(gs[r, col + 1])
        if col < len(frames):
            ax.imshow(frames[col])
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        if col in input_cols:
            ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes,
                                   fill=False, edgecolor=PINK, linewidth=4))
            if caption and col == min(input_cols):
                # caption under the first bordered cell, spanning the border region
                span = len(input_cols)
                ax.text(span / 2.0, 1.22, caption, transform=ax.transAxes,
                        ha="center", va="top", fontsize=11, color=PINK, clip_on=False)


def show_past_experiment(rgb_gt, seed_modality, mod_gt, results_by_seed,
                         n_input=4, n_frames=17, width=1.1, title=None, save_path=None):
    """rgb_gt / mod_gt: 17-frame GT videos. results_by_seed: {seed: {mod:..,'rgb':..}}.
    n_input: number of LAST frames given as input (pink-bordered + captioned)."""
    seeds = list(results_by_seed.keys())
    mod = seed_modality
    is_rgb = (mod == "rgb")
    input_cols = set(range(n_frames - n_input, n_frames))
    cap_text = f"{n_input} input frames"

    row_kinds = []          # (kind, label, video, highlight, caption)
    height_ratios = []

    # --- top GT reference block ---
    if not is_rgb:
        #row_kinds.append(("strip", f"{_label(mod)} GT", mod_gt, input_cols, cap_text))
        row_kinds.append(("strip", f"{_label(mod)} GT", mod_gt, input_cols, None))
        height_ratios.append(1)
        row_kinds.append(("strip", "RGB GT", rgb_gt, set(), None))
        height_ratios.append(1)
    else:
        #row_kinds.append(("strip", "RGB GT", rgb_gt, input_cols, cap_text))
        row_kinds.append(("strip", "RGB GT", rgb_gt, input_cols, None))
        height_ratios.append(1)

    # --- per-seed prediction blocks ---
    # per-seed loop
    for s in seeds:
        row_kinds.append(("header", f"seed = {s}", None, None, None))
        height_ratios.append(0.3)
        if not is_rgb:
            row_kinds.append(("strip", f"{_label(mod)} generation", results_by_seed[s][mod], input_cols, cap_text))
            height_ratios.append(1)
            row_kinds.append(("strip", "RGB generation", results_by_seed[s]["rgb"], set(), None))
            height_ratios.append(1)
        else:
            row_kinds.append(("strip", "RGB generation", results_by_seed[s]["rgb"], input_cols, cap_text))
            height_ratios.append(1)

    fig_w = (n_frames + 1) * width
    fig_h = sum(height_ratios) * width * 1.15   # a little extra for captions
    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="white")
    gs = fig.add_gridspec(len(row_kinds), n_frames + 1,
                          height_ratios=height_ratios, hspace=0.25, wspace=0.02)

    for r, (kind, label, video, highlight, caption) in enumerate(row_kinds):
        if kind == "header":
            ax = fig.add_subplot(gs[r, :])
            ax.axis("off")
            ax.text(0.5, 0.5, label, ha="center", va="center", fontsize=12, fontweight="bold")
            continue
        frames = _as_frames(video)
        _draw_row(fig, gs, r, frames, label, n_frames, highlight, caption=caption)

    if title:
        fig.suptitle(title, fontsize=16, fontweight="bold", x=0.55, y=1.0)
    plt.subplots_adjust(left=0.06, right=0.995, top=0.95, bottom=0.01)

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.show()
    plt.close(fig)
    return None



# --- video version (fully self-contained) ------------------------------------
def show_past_experiment_video(seed_modality, results_by_seed, n_input=4, width=128,
                               fps=4, border_color="#00c853", github_safe=False,
                               anim_format=None):
    """One COLUMN per seed: header "seed = N", top row = seed-modality
    prediction, bottom row = rgb prediction (single row if seed is rgb).

    Sync approach: the entire grid (headers + all cells) is composited, per
    timestep, into ONE media element. Because there is only a single <video>
    (or single animated <img>), every cell shares the same clock by
    construction -- there is nothing to drift and no sync JavaScript to be
    stripped by the notebook. This is what makes it stay synced in the browser
    (JupyterLab / classic Notebook), not just in VS Code. Trade-off vs the old
    N-videos layout: labels, borders and spacing are baked into the pixels, so
    the layout is fixed and not restylable after the fact.

    github_safe=False (default): a single autoplaying/looping <video> (mp4),
    truecolour.
    github_safe=True: a single looping truecolour animated <img> (APNG by
    default), which github.com and nbviewer render natively too, and which is
    likewise perfectly synced since it is one image. It stays truecolour on
    purpose: as a GIF this composite would have to fit every seed's modality
    and rgb rows into ONE shared 256-colour palette, which is what makes
    smooth modalities (depth, normals, optical flow) band. anim_format
    overrides ANIM_FORMAT for this call ("apng" | "webp" | "gif"); "webp" is
    ~4x smaller than APNG at nearly the same quality.

    n_input: number of LAST frames that get the colored border on the
    seed-modality (conditioned) row.
    """
    import base64, io, numpy as np
    import imageio
    from PIL import Image, ImageDraw, ImageFont
    from IPython.display import HTML, display

    def _hex2rgb(h):
        h = h.lstrip("#")
        return tuple(int(h[i:i+2], 16) for i in (0, 2, 4))

    def _paint_border(frames, color, t=4):
        """Draw a `t`-px colored border into the LAST n_input frames in-place."""
        rgb = _hex2rgb(color)
        n = len(frames)
        out = []
        for i, f in enumerate(frames):
            f = np.asarray(f).astype("uint8").copy()
            if i >= n - n_input:                 # only the last n_input frames
                f[:t, :, :] = rgb; f[-t:, :, :] = rgb
                f[:, :t, :] = rgb; f[:, -t:, :] = rgb
            out.append(f)
        return out

    def _frames_of(video, paint=False):
        frames = video if isinstance(video, (list, tuple)) else [video[i] for i in range(len(video))]
        frames = [np.asarray(f).astype("uint8") for f in frames]
        if paint:
            frames = _paint_border(frames, border_color)
        return frames

    seeds = list(results_by_seed.keys())
    is_rgb = (seed_modality == "rgb")

    # Collect frame lists. Top row = conditioned modality (bordered). Bottom row
    # = rgb (omitted when the seed modality already IS rgb).
    top = {s: _frames_of(results_by_seed[s][seed_modality], paint=True) for s in seeds}
    bot = None if is_rgb else {s: _frames_of(results_by_seed[s]["rgb"]) for s in seeds}

    n = len(seeds)
    T = min(len(top[s]) for s in seeds)
    if not is_rgb:
        T = min(T, *[len(bot[s]) for s in seeds])
    ch, cw = top[seeds[0]][0].shape[:2]

    def _fit(f):
        """Make every cell the reference (ch, cw) so the grid lines up even if
        the modality and rgb videos differ in resolution. LANCZOS keeps smooth
        modalities (depth / normals) smooth; the default/NEAREST filter would
        stair-step their gradients."""
        f = np.asarray(f).astype("uint8")
        if f.shape[0] == ch and f.shape[1] == cw:
            return f
        return np.asarray(Image.fromarray(f).resize((cw, ch), Image.LANCZOS))

    gap = 6
    header_h = 24
    n_rows = 1 if is_rgb else 2
    grid_w = n * cw + (n - 1) * gap
    grid_h = header_h + n_rows * ch + (n_rows - 1) * gap
    # Pad the canvas up to a multiple of 16 on each side. ffmpeg's macro-block
    # size is 16, so anything smaller makes imageio silently resize (and blur)
    # the frames; rounding up here avoids that. The grid is centered in the pad.
    def _ceil16(v):
        return (v + 15) // 16 * 16
    W, H = _ceil16(grid_w), _ceil16(grid_h)
    off_x = (W - grid_w) // 2
    off_y = (H - grid_h) // 2

    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 13)
    except Exception:
        font = ImageFont.load_default()

    def _text_size(draw, s):
        try:
            bb = draw.textbbox((0, 0), s, font=font)
            return bb[2] - bb[0], bb[3] - bb[1]
        except Exception:
            return draw.textsize(s, font=font)

    def compose(t):
        canvas = np.full((H, W, 3), 255, np.uint8)
        for j, s in enumerate(seeds):
            x = off_x + j * (cw + gap)
            y0 = off_y + header_h
            canvas[y0:y0 + ch, x:x + cw] = _fit(top[s][t])
            if not is_rgb:
                y1 = y0 + ch + gap
                canvas[y1:y1 + ch, x:x + cw] = _fit(bot[s][t])
        img = Image.fromarray(canvas)
        d = ImageDraw.Draw(img)
        for j, s in enumerate(seeds):
            x = off_x + j * (cw + gap)
            label = f"seed = {s}"
            tw, th = _text_size(d, label)
            d.text((x + (cw - tw) // 2, off_y + max(0, (header_h - th) // 2)),
                   label, fill=(0, 0, 0), font=font)
        return np.asarray(img)

    frames = [compose(t) for t in range(T)]
    disp_w = int(round(W * (width / float(cw))))

    if github_safe:
        data, mime = _frames_to_anim_bytes(frames, fps, anim_format)
        uri = f"data:{mime};base64," + base64.b64encode(data).decode("ascii")
        display(HTML(f"<img src='{uri}' width='{disp_w}' "
                     f"style='display:block;border-radius:6px'>"))
    else:
        buf = io.BytesIO()
        imageio.mimwrite(buf, frames, format="mp4", fps=fps)
        uri = "data:video/mp4;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
        display(HTML(f"<video src='{uri}' width='{disp_w}' autoplay loop muted playsinline "
                     f"style='display:block;border-radius:6px'></video>"))
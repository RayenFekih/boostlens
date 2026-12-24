"""Draw docs/assets/diagram.gif: the boostlens pipeline, lit up step by step.

    uv run --with pillow python docs/assets/demo.py      (needs Chrome or Edge)

Each frame is an HTML page, screenshotted by headless Chrome, then joined into a GIF by Pillow.
The numbers are copied from one `auto()` run on the published AI4I data, replayed from the cached
LLM answers: `lens.auto(invalid=["PWF", "TWF", "HDF"])` on `benchmarks.datasets.lens("ai4i")`.
"""

import pathlib
import shutil
import subprocess
import tempfile

from PIL import Image

HERE = pathlib.Path(__file__).resolve().parent
WIDTH, HEIGHT = 1200, 630
BROWSERS = [
    "C:/Program Files/Google/Chrome/Application/chrome.exe",
    "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
    "google-chrome",
    "chromium",
]

# Icons: simple strokes on a 24 x 24 grid, drawn for this GIF.
ICONS = {
    "data": '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M3 9h18M3 14h18M9 4v16"/>',
    "diagnose": '<circle cx="10.5" cy="10.5" r="6.5"/><path d="M15.5 15.5 21 21M7.5 12l2-3 2 4 1.5-2"/>',
    "suggest": '<path d="M4 5h16v11H9l-5 4z"/><path d="M12 7.5l1 2 2 1-2 1-1 2-1-2-2-1 2-1z"/>',
    "apply": '<path d="M9 3h6M10 3v6l-5 9a2 2 0 0 0 2 3h10a2 2 0 0 0 2-3l-5-9V3"/><path d="M7.5 15h9"/>',
    "result": '<path d="M7 4h10v5a5 5 0 0 1-10 0z"/><path d="M7 6H4a3 3 0 0 0 3 4M17 6h3a3 3 0 0 1-3 4M12 14v4M8 21h8"/>',
}
ACTOR = {"code": "#0e7c86", "llm": "#7c3aed"}
NODES = [  # icon, name, role, actor, card lines
    (
        "data",
        "Your model",
        "XGBoost + pandas",
        "code",
        ["XGBClassifier, 11 features", "validation AP <b>0.985</b>", "<i>looks great</i>"],
    ),
    (
        "diagnose",
        "diagnose()",
        "11 rule-based checks",
        "code",
        [
            '<span class="w">&#9888;</span> leak: PWF, TWF, HDF',
            '<span class="w">&#9888;</span> only 3.4% failures',
            '<span class="q">?</span> asks if known in advance',
        ],
    ),
    (
        "suggest",
        "suggest()",
        "LLM, summary only",
        "llm",
        ["no rows, no test set", "6 ideas as JSON", "each one checked by code"],
    ),
    (
        "apply",
        "apply()",
        "same 5 folds",
        "code",
        [
            '<span class="y">&#10003;</span> n_estimators=34',
            '<span class="y">&#10003;</span> process &minus; air temperature',
            '<span class="n">&#10005;</span> 3 rejected',
        ],
    ),
    (
        "result",
        "Result",
        "proof you can keep",
        "code",
        [
            "honest 0.816 &rarr; <b>0.872</b>",
            "locked test <b>0.844</b>, used once",
            "<code>to_python()</code> export",
        ],
    ),
]
NODE, GAP, LEFT, TOP = 206, 30, 25, 215  # box width, space between boxes, lane position

CSS = f"""
* {{ box-sizing: border-box; margin: 0; }}
body {{ width: {WIDTH}px; height: {HEIGHT}px; overflow: hidden; background: #ffffff; color: #0f172a;
       font-family: 'Segoe UI', 'Helvetica Neue', Arial, sans-serif; position: relative; }}
.head {{ position: absolute; left: 0; right: 0; top: 34px; text-align: center; }}
.head svg {{ height: 64px; width: auto; }}
.tag {{ color: #475569; font-size: 21px; margin-top: 6px; }}
.lane {{ position: absolute; left: {LEFT}px; top: {TOP}px; display: flex; gap: {GAP}px; }}
.node {{ width: {NODE}px; text-align: center; }}
.box {{ height: 124px; border-radius: 14px; border: 2px solid #e2e8f0; background: #f8fafc;
       display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 4px;
       opacity: 0.35; }}
.node.on .box {{ opacity: 1; background: #ffffff; box-shadow: 0 6px 18px rgba(15, 23, 42, 0.10); }}
.node.now .box {{ border-width: 3px; }}
.icon {{ width: 46px; height: 46px; border-radius: 50%; display: flex; align-items: center;
        justify-content: center; color: #ffffff; }}
.icon svg {{ width: 26px; height: 26px; }}
.name {{ font-family: Consolas, 'Cascadia Mono', monospace; font-weight: 700; font-size: 17px; }}
.role {{ color: #64748b; font-size: 13px; }}
.card {{ margin-top: 16px; border-radius: 10px; border: 1px solid #e2e8f0; border-top: 4px solid;
        padding: 10px 6px; text-align: center; font-size: 15px; line-height: 1.7;
        background: #f8fafc; visibility: hidden; }}
.node.on .card {{ visibility: visible; }}
.card b {{ color: #0f172a; }} .card i {{ color: #64748b; }}
.card code {{ font-family: Consolas, monospace; font-size: 13.5px; }}
.w, .q {{ color: #d97706; font-weight: 700; }}
.y {{ color: #16a34a; font-weight: 700; }} .n {{ color: #dc2626; font-weight: 700; }}
svg.arrows {{ position: absolute; left: 0; top: 0; width: {WIDTH}px; height: {HEIGHT}px; }}
.legend {{ position: absolute; left: 0; right: 0; bottom: 62px; display: flex; justify-content: center;
          gap: 34px; font-size: 16px; color: #334155; }}
.legend span::before {{ content: ""; display: inline-block; width: 13px; height: 13px; border-radius: 50%;
          margin-right: 8px; vertical-align: -1px; background: var(--c); }}
"""


def center(i: int) -> float:
    return LEFT + i * (NODE + GAP) + NODE / 2


def diagram(lit: int, final: bool = False) -> str:
    """The pipeline with nodes 0..lit lit up; the newest one outlined, unless `final`."""
    nodes = []
    for i, (icon, name, role, actor, lines) in enumerate(NODES):
        color = ACTOR[actor]
        state = ("on" if i <= lit else "") + (" now" if i == lit and not final else "")
        svg = (
            '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
            f'stroke-linecap="round" stroke-linejoin="round">{ICONS[icon]}</svg>'
        )
        border = f"border-color:{color}" if i == lit and not final else ""
        nodes.append(
            f'<div class="node {state}"><div class="box" style="{border}">'
            f'<div class="icon" style="background:{color}">{svg}</div>'
            f'<div class="name">{name}</div><div class="role">{role}</div></div>'
            f'<div class="card" style="border-top-color:{color}">{"<br>".join(lines)}</div></div>'
        )
    arrows = []
    for i in range(len(NODES) - 1):  # between the boxes
        x1 = LEFT + (i + 1) * NODE + i * GAP + 4
        on = i < lit
        arrows.append(
            f'<line x1="{x1}" y1="277" x2="{x1 + GAP - 10}" y2="277" '
            f'stroke="{"#334155" if on else "#cbd5e1"}" stroke-width="2.5" '
            f'marker-end="url(#{"a" if on else "b"})"/>'
        )
    loop_on = lit >= 3  # the auto() loop, from apply() back to diagnose()
    start, end = center(3), center(1)
    arrows.append(
        f'<path d="M {start} 213 C {start} 168, {end} 168, {end} 209" fill="none" '
        f'stroke="{"#0e7c86" if loop_on else "#e2e8f0"}" stroke-width="2.5" stroke-dasharray="7 6" '
        f'marker-end="url(#{"c" if loop_on else "d"})"/>'
        f'<text x="{(start + end) / 2}" y="168" text-anchor="middle" font-size="15" '
        f'font-family="Consolas, monospace" fill="{"#0e7c86" if loop_on else "#cbd5e1"}" '
        'font-weight="700">auto() repeats until a round keeps nothing</text>'
    )
    markers = "".join(
        f'<marker id="{k}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" '
        f'orient="auto"><path d="M0 0 L10 5 L0 10 z" fill="{c}"/></marker>'
        for k, c in (("a", "#334155"), ("b", "#cbd5e1"), ("c", "#0e7c86"), ("d", "#e2e8f0"))
    )
    logo = (HERE / "logo.svg").read_text(encoding="utf-8")
    legend = "".join(
        f'<span style="--c:{ACTOR[k]}">{label}</span>'
        for k, label in (("code", "code decides"), ("llm", "LLM suggests"))
    )
    return (
        f"<html><head><style>{CSS}</style></head><body>"
        f'<div class="head">{logo}<div class="tag">Why your XGBoost model underperforms, '
        "and what actually fixes it</div></div>"
        f'<svg class="arrows"><defs>{markers}</defs>{"".join(arrows)}</svg>'
        f'<div class="lane">{"".join(nodes)}</div><div class="legend">{legend}</div></body></html>'
    )


def frames() -> list[tuple[str, int]]:
    """(html, milliseconds) for every frame; the last holds the whole diagram."""
    out = [(diagram(-1), 1200)]
    out += [(diagram(i), 2600 if i in (1, 3) else 2000) for i in range(len(NODES))]
    out.append((diagram(len(NODES) - 1, final=True), 7000))
    return out


def browser() -> str:
    for name in BROWSERS:
        found = shutil.which(name) or (name if pathlib.Path(name).exists() else None)
        if found:
            return found
    raise SystemExit("Needs Chrome or Edge to draw the frames.")


def main() -> None:
    chrome = browser()
    images, durations = [], []
    with tempfile.TemporaryDirectory() as tmp:
        for i, (html, ms) in enumerate(frames()):
            source, shot = pathlib.Path(tmp, f"{i}.html"), pathlib.Path(tmp, f"{i}.png")
            source.write_text(html, encoding="utf-8")
            subprocess.run(
                [
                    chrome,
                    "--headless=new",
                    "--disable-gpu",
                    "--disable-lcd-text",
                    "--hide-scrollbars",
                    f"--window-size={WIDTH},{HEIGHT}",
                    f"--screenshot={shot}",
                    source.as_uri(),
                ],
                check=True,
                capture_output=True,
            )
            images.append(Image.open(shot).convert("RGB").copy())
            durations.append(ms)
    frames_p = [im.quantize(colors=256, method=Image.Quantize.MEDIANCUT) for im in images]
    out = HERE / "diagram.gif"
    frames_p[0].save(
        out, save_all=True, append_images=frames_p[1:], duration=durations, loop=0, optimize=True
    )
    print(
        f"{out}: {len(images)} frames, {sum(durations) / 1000:.0f} s, "
        f"{out.stat().st_size / 1024:.0f} KB"
    )


if __name__ == "__main__":
    main()

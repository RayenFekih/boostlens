"""Draw docs/assets/demo.gif: one `auto()` run on the published AI4I data, step by step.

    uv run --with pillow python docs/assets/demo.py      (needs Chrome or Edge)

Each frame is an HTML page, screenshotted by headless Chrome, then joined into a GIF by Pillow.
The numbers are copied from that run, replayed from the cached LLM answers:
`lens.auto(invalid=["PWF", "TWF", "HDF"])` on `benchmarks.datasets.lens("ai4i")`.
"""

import pathlib
import shutil
import subprocess
import tempfile

from PIL import Image

HERE = pathlib.Path(__file__).resolve().parent
WIDTH, HEIGHT = 960, 500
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
    "answer": '<circle cx="12" cy="8" r="4"/><path d="M4 21c1-4.5 4.5-7 8-7s7 2.5 8 7"/>',
    "suggest": '<path d="M4 5h16v11H9l-5 4z"/><path d="M12 7.5l1 2 2 1-2 1-1 2-1-2-2-1 2-1z"/>',
    "apply": '<path d="M9 3h6M10 3v6l-5 9a2 2 0 0 0 2 3h10a2 2 0 0 0 2-3l-5-9V3"/><path d="M7.5 15h9"/>',
    "result": '<path d="M7 4h10v5a5 5 0 0 1-10 0z"/><path d="M7 6H4a3 3 0 0 0 3 4M17 6h3a3 3 0 0 1-3 4M12 14v4M8 21h8"/>',
}
STEPS = [
    ("data", "Your model"),
    ("diagnose", "diagnose()"),
    ("answer", "You confirm"),
    ("suggest", "suggest()"),
    ("apply", "apply()"),
    ("result", "Result"),
]

CSS = """
* { box-sizing: border-box; margin: 0; }
body { width: 960px; height: 500px; overflow: hidden; background: #ffffff;
       font-family: 'Segoe UI', 'Helvetica Neue', Arial, sans-serif; color: #0f172a; }
.wrap { display: grid; grid-template-columns: 210px 1fr; height: 500px; }
.side { background: #0f172a; padding: 22px 14px; display: flex; flex-direction: column; gap: 6px; }
.brand { color: #f1f5f9; font-size: 22px; font-weight: 700; padding: 0 8px 18px; letter-spacing: -0.5px; }
.brand span { color: #2dd4bf; font-weight: 400; }
.step { display: flex; align-items: center; gap: 12px; padding: 10px; border-radius: 8px;
        color: #64748b; font-size: 15px; }
.step svg { width: 24px; height: 24px; flex: none; }
.step.done { color: #94a3b8; }
.step.now { background: #0e7c86; color: #ffffff; font-weight: 600; }
.loop { margin-top: auto; color: #64748b; font-size: 12px; padding: 0 8px; line-height: 1.5; }
.loop b { color: #2dd4bf; }
.main { padding: 26px 32px; display: flex; flex-direction: column; gap: 14px; }
h1 { font-size: 24px; font-weight: 700; letter-spacing: -0.3px; }
.sub { color: #64748b; font-size: 15px; margin-top: -8px; }
code, .code { font-family: Consolas, 'Cascadia Mono', Menlo, monospace; }
.code { background: #0f172a; color: #e2e8f0; border-radius: 8px; padding: 14px 16px; font-size: 15px;
        line-height: 1.55; white-space: pre; }
.code .k { color: #2dd4bf; } .code .s { color: #fbbf24; } .code .c { color: #64748b; }
.card { border: 1px solid #e2e8f0; border-left: 5px solid #94a3b8; border-radius: 8px;
        padding: 10px 14px; font-size: 15px; line-height: 1.45; background: #f8fafc; }
.card.warn { border-left-color: #f59e0b; } .card.info { border-left-color: #0e7c86; }
.card.ask { border-left-color: #7c3aed; background: #f5f3ff; }
.tag { font-size: 12px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.5px;
       margin-right: 8px; }
.warn .tag { color: #b45309; } .info .tag { color: #0e7c86; } .ask .tag { color: #7c3aed; }
.bars { display: flex; flex-direction: column; gap: 10px; }
.bar { display: grid; grid-template-columns: 220px 1fr 64px; align-items: center; gap: 12px;
       font-size: 15px; }
.track { height: 22px; background: #f1f5f9; border-radius: 5px; overflow: hidden; }
.fill { height: 100%; border-radius: 5px; }
.num { font-weight: 700; font-variant-numeric: tabular-nums; text-align: right; }
.rows { display: flex; flex-direction: column; gap: 7px; }
.row { display: grid; grid-template-columns: 30px 1fr 250px; align-items: center; gap: 10px;
       font-size: 15px; padding: 7px 12px; border-radius: 7px; background: #f8fafc;
       border: 1px solid #e2e8f0; }
.mark { width: 24px; height: 24px; border-radius: 50%; color: #fff; font-weight: 700;
        display: flex; align-items: center; justify-content: center; font-size: 14px; }
.yes { background: #16a34a; } .no { background: #dc2626; } .wait { background: #cbd5e1; }
.why { color: #475569; font-size: 13px; text-align: right; }
.row.kept { background: #f0fdf4; border-color: #bbf7d0; }
.note { color: #475569; font-size: 14px; line-height: 1.5; }
.note b { color: #0f172a; }
.big { display: flex; gap: 18px; }
.stat { flex: 1; border: 1px solid #e2e8f0; border-radius: 10px; padding: 14px 16px; background: #f8fafc; }
.stat .label { color: #64748b; font-size: 13px; }
.stat .value { font-size: 30px; font-weight: 700; margin-top: 2px; }
.stat .value small { font-size: 15px; color: #64748b; font-weight: 400; }
.good { color: #16a34a; } .bad { color: #dc2626; }
.end { height: 500px; align-items: center; justify-content: center; text-align: center; gap: 18px; }
.end h1 { font-size: 30px; }
"""


def side(active: int) -> str:
    items = []
    for i, (icon, label) in enumerate(STEPS):
        state = "now" if i == active else "done" if i < active else ""
        svg = (
            '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" '
            f'stroke-linecap="round" stroke-linejoin="round">{ICONS[icon]}</svg>'
        )
        items.append(f'<div class="step {state}">{svg}{label}</div>')
    return (
        '<div class="side"><div class="brand">boost<span>lens</span></div>'
        + "".join(items)
        + '<div class="loop"><b>auto()</b> repeats diagnose, suggest and apply until a round '
        "keeps nothing.</div></div>"
    )


def page(active: int, title: str, sub: str, body: str) -> str:
    main = f'<div class="main"><h1>{title}</h1><div class="sub">{sub}</div>{body}</div>'
    return f'<html><head><style>{CSS}</style></head><body><div class="wrap">{side(active)}{main}</div></body></html>'


def bar(label: str, value: float, color: str, scale: float = 1.0) -> str:
    width = 100 * value / scale
    return (
        f'<div class="bar"><div>{label}</div><div class="track"><div class="fill" '
        f'style="width:{width:.1f}%;background:{color}"></div></div>'
        f'<div class="num">{value:.3f}</div></div>'
    )


def row(state: str, change: str, why: str) -> str:
    mark = {"yes": "&#10003;", "no": "&#10005;", "wait": ""}[state]
    kept = " kept" if state == "yes" else ""
    return (
        f'<div class="row{kept}"><div class="mark {state}">{mark}</div><div>{change}</div>'
        f'<div class="why">{why}</div></div>'
    )


START = (
    '<div class="code"><span class="k">from</span> boostlens <span class="k">import</span> BoostLens\n\n'
    'lens = BoostLens(model, X, y, <span class="s">"average_precision"</span>)\n'
    "report = lens.diagnose()</div>"
)
LEAK = (
    '<div class="card warn"><span class="tag">warning</span>leakage: almost perfect in validation '
    "(AUC 0.993), which is rare on real data. It would lose the most without "
    "<code>PWF</code>, <code>TWF</code>, <code>HDF</code>.</div>"
)
IMBALANCE = (
    '<div class="card info"><span class="tag">info</span>imbalance: only 3.4% of rows '
    "(271 of 8,000) are failures.</div>"
)
QUESTION = (
    '<div class="card ask"><span class="tag">question</span>Are <code>PWF</code>, <code>TWF</code>, '
    "<code>HDF</code> all known at the moment you make a prediction?</div>"
)
ANSWER = (
    '<div class="code"><span class="c"># No: they are failure-mode flags, set after the failure.</span>\n'
    'result = lens.auto(invalid=[<span class="s">"PWF"</span>, <span class="s">"TWF"</span>, '
    '<span class="s">"HDF"</span>])</div>'
)
SENT = (
    '<div class="note">Sent: feature names, your context, scores and findings. '
    "<b>Never rows, never the test set.</b> Each proposal is checked by code, then tested.</div>"
)
PLAN = [
    ("Drop <code>OSF</code>, <code>RNF</code>", "the other failure flags"),
    ("Set <code>n_estimators=34</code>", "validation peaks at round 34"),
    ("Add <code>speed &times; torque</code>", "proportional to mechanical power"),
    ("Add <code>process &minus; air temperature</code>", "the machine's heat gradient"),
    ("Set <code>scale_pos_weight=28.5</code>", "29 negatives per failure"),
]
TESTED = [
    ("no", "fell 0.816 &rarr; 0.782"),
    ("yes", "+0.016, more than noise 0.014"),
    ("no", "+0.025, within noise 0.028"),
    ("yes", "+0.041, more than noise 0.018"),
    ("no", "fell 0.872 &rarr; 0.861"),
]


def plan_rows(shown: int, tested: int) -> str:
    rows = []
    for i, (change, reason) in enumerate(PLAN[:shown]):
        if i < tested:
            rows.append(row(TESTED[i][0], change, TESTED[i][1]))
        else:
            rows.append(row("wait", change, reason))
    return '<div class="rows">' + "".join(rows) + "</div>"


def frames() -> list[tuple[str, int]]:
    """(html, milliseconds) for every frame."""
    out = []
    first = "AI4I predictive maintenance: 10,000 machine runs, 11 features"
    out.append(
        (
            page(
                0,
                "A model that looks great",
                first,
                START + bar("validation average precision", 0.985, "#0e7c86"),
            ),
            2600,
        )
    )
    sub = "11 checks, computed by code. No LLM yet."
    out.append((page(1, "Diagnose", sub, LEAK), 1800))
    out.append((page(1, "Diagnose", sub, LEAK + IMBALANCE), 1500))
    out.append((page(1, "Diagnose", sub, LEAK + IMBALANCE + QUESTION), 3000))
    sub = "Only you can say what is known at prediction time."
    out.append((page(2, "You answer the question", sub, ANSWER), 1800))
    honest = ANSWER + '<div class="bars">' + bar("before: with the flags", 0.985, "#94a3b8")
    out.append((page(2, "You answer the question", sub, honest + "</div>"), 1200))
    out.append(
        (
            page(
                2,
                "You answer the question",
                sub,
                honest
                + bar("after: honest baseline", 0.816, "#0e7c86")
                + "</div>"
                + '<div class="note">The 0.985 was the leak. Every change is now judged '
                "from <b>0.816</b>.</div>",
            ),
            3000,
        )
    )
    sub = "The LLM proposes experiments in a fixed JSON schema."
    for shown in range(1, len(PLAN) + 1):
        ms = 3000 if shown == len(PLAN) else 700
        out.append((page(3, "Suggest", sub, SENT + plan_rows(shown, 0)), ms))
    sub = "Same 5 folds. Kept only if the gain beats the fold noise."
    for tested in range(1, len(PLAN) + 1):
        ms = 3600 if tested == len(PLAN) else 1300
        out.append((page(4, "Apply: test each one", sub, plan_rows(len(PLAN), tested)), ms))
    stats = (
        '<div class="big">'
        '<div class="stat"><div class="label">Validation, honest baseline &rarr; final</div>'
        '<div class="value">0.816 &rarr; <span class="good">0.872</span></div></div>'
        '<div class="stat"><div class="label">Locked test set, used once</div>'
        '<div class="value">0.844 <small>vs 0.950 with the leak</small></div></div></div>'
    )
    code = (
        '<div class="code"><span class="c"># print(result.to_python()): the winner as plain Python</span>\n'
        '<span class="k">def</span> add_features(df):\n'
        "    df = df.copy()\n"
        '    df[<span class="s">"Process temperature_minus_Air temperature"</span>] = (\n'
        '        df[<span class="s">"Process temperature"</span>] - df[<span class="s">"Air temperature"</span>])\n'
        '    <span class="k">return</span> df\n\n'
        'model = XGBClassifier(max_depth=<span class="s">4</span>, n_estimators=<span class="s">34</span>, ...)</div>'
    )
    note = (
        '<div class="note">Round 2 tried 4 more ideas and kept none, so <b>auto()</b> stopped. '
        "It still asks: are <code>OSF</code> and <code>RNF</code> known when you predict?</div>"
    )
    sub = "2 rounds, 11 steps, every number logged with the reason it was kept or rejected."
    out.append((page(5, "Proof, not promises", sub, stats + note), 2200))
    out.append((page(5, "Proof, not promises", sub, stats + note + code), 4500))
    logo = (HERE / "logo.svg").read_text(encoding="utf-8")
    end = (
        f'<div class="main end">{logo}<h1>Diagnose. Suggest. Test. Prove.</h1>'
        '<div class="sub">Why your XGBoost model underperforms, and what actually fixes it.</div></div>'
    )
    out.append(
        (
            f"<html><head><style>{CSS} .end h1{{margin-top:8px}} .wrap{{display:block}}</style>"
            f'</head><body><div class="wrap">{end}</div></body></html>',
            3500,
        )
    )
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
    frames_p = [im.quantize(colors=128, method=Image.Quantize.MEDIANCUT) for im in images]
    out = HERE / "demo.gif"
    frames_p[0].save(
        out, save_all=True, append_images=frames_p[1:], duration=durations, loop=0, optimize=True
    )
    print(
        f"{out}: {len(images)} frames, {sum(durations) / 1000:.0f} s, "
        f"{out.stat().st_size / 1024:.0f} KB"
    )


if __name__ == "__main__":
    main()

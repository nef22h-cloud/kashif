"""Session report: CSV of every sample, JSON summary and an Arabic HTML report with charts."""
import base64
import csv
import html
import io
import json
from pathlib import Path

import numpy as np

from .scoring import FEATURES, level

DISCLAIMER = (
    "هذا التقرير يقيس انحراف السلوك عن خط الأساس الخاص بالشخص نفسه (توتر، حمل ذهني، استثارة). "
    "لا يوجد أي مؤشر جسدي أو وجهي ثبت علمياً أنه يدل على الكذب، والدراسات تضع دقة كشف الكذب من السلوك "
    "قرب 54٪ فقط. الانحراف المرتفع قد يعني الكذب أو الخوف أو الإحراج أو التعب أو أي سؤال حساس. "
    "لا تستخدم هذه النتائج وحدها لاتهام أي شخص أو لاتخاذ قرار يمسّه."
)


def _chart(samples, segments, baseline_end):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = [s["t"] for s in samples]
    v = [s["index"] for s in samples]
    fig, ax = plt.subplots(figsize=(11, 3.4), dpi=110)
    ax.axhspan(0, 25, color="#e6f4ea")
    ax.axhspan(25, 50, color="#fff4e0")
    ax.axhspan(50, 100, color="#fde7e7")
    for i, sg in enumerate(segments):
        ax.axvline(sg["start"], color="#555", lw=0.8, ls="--")
        ax.text(sg["start"], 96, sg["label"], fontsize=8, va="top")
    ax.axvline(baseline_end, color="#0d7680", lw=1.2)
    ax.plot(t, v, color="#0d7680", lw=2)
    ax.set_ylim(0, 100)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("deviation index")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def summarize(samples, segments):
    rows = []
    for sg in segments:
        ss = [s for s in samples if s["segment"] == sg["label"]]
        if not ss:
            continue
        idx = np.array([s["index"] for s in ss])
        drv = {}
        for s in ss:
            for k in s["drivers"]:
                drv[k] = drv.get(k, 0) + 1
        top = sorted(drv, key=drv.get, reverse=True)[:3]
        rows.append(dict(label=sg["label"], question=sg.get("question", ""), start=sg["start"],
                         duration=ss[-1]["t"] - ss[0]["t"], mean=float(idx.mean()), peak=float(idx.max()),
                         latency=sg.get("latency"), drivers=top))
    return rows


def write(out_dir, samples, segments, baseline, baseline_end, meta):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    keys = list(FEATURES)

    with open(out / "samples.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["t", "segment", "index", "raw"] + keys + [f"z_{k}" for k in keys])
        for s in samples:
            w.writerow([f"{s['t']:.2f}", s["segment"] or "", f"{s['index']:.1f}", f"{s['raw']:.1f}"]
                       + [("" if k not in s["features"] else f"{s['features'][k]:.4f}") for k in keys]
                       + [("" if k not in s["contrib"] else f"{s['contrib'][k][0]:.2f}") for k in keys])

    rows = summarize(samples, segments)
    summary = dict(meta=meta, baseline_mean=baseline.mean, baseline_std=baseline.std, segments=rows)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    chart = _chart(samples, segments, baseline_end) if samples else ""
    ar = lambda k: FEATURES[k][4]
    trs = []
    for r in rows:
        tag, ar_level, _ = level(r["mean"])
        lat = f"{r['latency']:.2f} ث" if r["latency"] is not None else "—"
        trs.append(
            f"<tr><td>{html.escape(r['label'])}</td><td>{html.escape(r['question'])}</td>"
            f"<td>{r['mean']:.0f}</td><td>{r['peak']:.0f}</td><td>{ar_level}</td><td>{lat}</td>"
            f"<td>{'، '.join(ar(k) for k in r['drivers']) or '—'}</td></tr>")
    base_rows = "".join(
        f"<tr><td>{ar(k)}</td><td>{baseline.mean[k]:.3f}</td><td>{baseline.std[k]:.3f}</td></tr>"
        for k in baseline.mean)
    all_idx = [s["index"] for s in samples] or [0]

    page = f"""<!DOCTYPE html><html lang="ar" dir="rtl"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>تقرير التحليل السلوكي</title>
<style>body{{font:16px/1.6 system-ui,Tahoma,sans-serif;margin:0;background:#fafafa;color:#1a1817}}
main{{max-width:1100px;margin:auto;padding:24px}}h1{{font-size:34px;margin:0 0 4px}}
.warn{{background:#fff4e0;border-right:5px solid #e08a00;padding:12px 16px;margin:16px 0}}
table{{border-collapse:collapse;width:100%;background:#fff;margin:12px 0}}td,th{{border:1px solid #ddd;padding:8px;text-align:right}}
th{{background:#0d7680;color:#fff}}img{{max-width:100%;background:#fff}}.k{{display:flex;gap:24px;flex-wrap:wrap}}
.k div{{background:#fff;padding:12px 18px;border:1px solid #ddd}}.k b{{font-size:28px;display:block}}</style></head>
<body><main><h1>تقرير التحليل السلوكي</h1><div>{html.escape(meta.get('started', ''))} · المصدر: {html.escape(str(meta.get('source', '')))}</div>
<div class="warn">{DISCLAIMER}</div>
<div class="k"><div><b>{np.mean(all_idx):.0f}</b>متوسط مؤشر الانحراف</div><div><b>{np.max(all_idx):.0f}</b>أعلى قيمة</div>
<div><b>{len(rows)}</b>أسئلة/مقاطع</div><div><b>{meta.get('duration', 0):.0f} ث</b>مدة الجلسة</div></div>
<h2>مؤشر الانحراف عبر الزمن</h2>{f'<img src="data:image/png;base64,{chart}">' if chart else '<p>لا توجد بيانات.</p>'}
<h2>النتائج لكل سؤال</h2><table><tr><th>المقطع</th><th>السؤال</th><th>المتوسط</th><th>الذروة</th><th>المستوى</th><th>زمن الاستجابة</th><th>أبرز المؤشرات</th></tr>
{''.join(trs) or '<tr><td colspan="7">لم يتم تحديد أسئلة (اضغط N أثناء الجلسة).</td></tr>'}</table>
<h2>خط الأساس (السلوك الطبيعي للشخص)</h2><table><tr><th>المؤشر</th><th>المتوسط</th><th>الانحراف المعياري</th></tr>{base_rows}</table>
<p>كيف تقرأ النتائج: قارن الأسئلة ببعضها لا بالأرقام المطلقة. سؤال حساس يرفع المؤشر عند الصادق والكاذب معاً؛
المهم هو النمط المتكرر عند نفس النوع من الأسئلة، ثم التحقق منه بأدلة خارجية.</p></main></body></html>"""
    (out / "report.html").write_text(page, encoding="utf-8")
    return out / "report.html"

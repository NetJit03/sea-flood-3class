"""Phase 8b: visual check of EVERY input window (train, val, test) - is the reference label plausible?

Question: where the label says "flood" but the SAR pair shows no water signature, is the flood real
(radar cannot see it: canopy, built-up, wind-roughened water) or was the area drawn too wide?
SAR alone cannot answer that, so each window is shown with independent evidence:

  row 1: post VV | pre VV | change post-pre VV | Sentinel-2 true colour (closest clear-ish date, +-3 days)
  row 2: label on post VV | label outline on Sentinel-2 false colour (B12/B8/B4: water = dark blue/black)
         | flood split into SAR-visible / SAR-INVISIBLE | ESA WorldCover
  + a Google Maps satellite link for high-resolution context (opens at the window centre).

Blind review: windows are shuffled and shown only as W001..W121; split, AOI, event and dates are hidden
(Sentinel-2 is shown as an offset in days from the SAR post scene).  The key is written separately to
review_key.csv - do NOT open it before the review is finished.  Geography can still give hints: a
limitation stated in the report.

  build      : python scripts/10_visual_check.py build [--no-s2] [--limit N]
               -> <drive>/outputs/visual_check/review/ (review.html + img/W###.jpg), review_bundle.zip,
                  review_key.csv (hidden key), window_stats.csv.  Re-running skips finished windows.
  vh         : python scripts/10_visual_check.py vh   (after build; VH supplement, no Earth Engine)
               -> review/img/W###_vh.jpg, vh_stats.csv, vh_bundle.zip
  summarize  : python scripts/10_visual_check.py summarize <answers.csv>
               -> outputs/visual_check/summary_by_window.csv, summary_by_split.csv, summary_by_aoi.csv
Pre-specified use (docs/DESIGN_DECISIONS row 26): TRAIN/VAL windows rated "major" overall are the
only candidates for exclusion in a v2; TEST ratings are reported, never used to change test labels.
"""
from __future__ import annotations

import argparse
import html
import importlib.util
import io
import json
import shutil
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.features import decode  # noqa: E402
from src.utils import load_config  # noqa: E402

_spec = importlib.util.spec_from_file_location("d09", ROOT / "scripts" / "09_diagnostics.py")
d09 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(d09)                                   # reuse lc_group, LC_NAMES, find_params

DISPLAY = 512                                                     # pixels per panel side
WC_COLORS = {10: "#006400", 20: "#ffbb22", 30: "#ffff4c", 40: "#f096ff", 50: "#fa0000", 60: "#b4b4b4",
             70: "#f0f0f0", 80: "#0064c8", 90: "#0096a0", 95: "#00cf75", 100: "#fae6a0"}
WC_NAMES = {10: "tree", 20: "shrub", 30: "grass", 40: "crop", 50: "built", 60: "bare", 80: "water",
            90: "herb. wetland", 95: "mangrove"}
QUESTIONS = [  # (key, Thai question, [(code, label)])
    ("align", "1. label วางตรงตำแหน่งกับภาพไหม",
     [("ok", "ตรง"), ("shifted", "เลื่อน/ไม่ตรง"), ("unsure", "บอกไม่ได้")]),
    ("over", "2. วาดเกิน: polygon น้ำท่วมทับพื้นที่ที่ดูแห้งชัดเจน",
     [("none", "ไม่มี"), ("minor", "เล็กน้อย"), ("major", "มาก"), ("unsure", "บอกไม่ได้")]),
    ("under", "3. วาดขาด: มีน้ำชัดเจน (มืดและมืดลง) แต่ไม่ได้ label",
     [("none", "ไม่มี"), ("minor", "เล็กน้อย"), ("major", "มาก"), ("unsure", "บอกไม่ได้")]),
    ("invis_lc", "4. น้ำท่วมที่เรดาร์มองไม่เห็น (สีแดง) ส่วนใหญ่อยู่บน",
     [("tree", "ป่า/สวน"), ("urban", "เมือง/ชุมชน"), ("crop", "นา/ไร่"), ("grass", "ทุ่ง/พื้นที่ชุ่มน้ำ"),
      ("mixed", "ปนกัน"), ("na", "แทบไม่มีสีแดง")]),
    ("s2", "5. Sentinel-2 ตรงบริเวณสีแดงแสดงว่า",
     [("water", "มีน้ำ"), ("dry", "แห้ง"), ("cloud", "เมฆ/ไม่มีภาพ"), ("na", "ไม่เกี่ยว")]),
    ("verdict", "6. สรุปคุณภาพ label ของ window นี้",
     [("good", "ดี"), ("minor", "มีปัญหาเล็กน้อย"), ("major", "มีปัญหาใหญ่")]),
]


# ------------------------------------------------------------------ data
def block(a: np.ndarray, step: int, how: str = "mean") -> np.ndarray:
    if step == 1:
        return a
    if how == "sub":
        return a[step // 2::step, step // 2::step]
    h, w = (a.shape[0] // step) * step, (a.shape[1] // step) * step
    return np.nanmean(a[:h, :w].reshape(h // step, step, w // step, step), axis=(1, 3))


def window_stats(d: dict, y: np.ndarray, t_water: float, t_darken: float) -> tuple[dict, np.ndarray]:
    valid = y != 255
    flood = valid & (y == 2)
    visible = (d["post_VV"] < t_water) | (d["diff_VV"] < t_darken)
    invis = flood & ~visible
    n_flood = int(flood.sum())
    s = {"n_valid": int(valid.sum()), "flood_frac": flood.sum() / max(valid.sum(), 1),
         "invisible_frac_of_flood": invis.sum() / n_flood if n_flood else np.nan,
         "fallback_pre_frac": float(((d["n_pre_dry"] == 0) & valid).sum() / max(valid.sum(), 1)),
         "hand_p50_invisible_flood": float(np.median(d["hand"][invis])) if invis.any() else np.nan,
         "hand_p50_visible_flood": float(np.median(d["hand"][flood & visible])) if (flood & visible).any() else np.nan}
    g = d09.lc_group(d["worldcover"])
    for i, n in enumerate(d09.LC_NAMES):
        s[f"invisible_on_{n.replace('/', '_').replace(' ', '_')}"] = (invis & (g == i)).sum() / invis.sum() if invis.any() else np.nan
    cat = np.full(y.shape, 0, np.uint8)                          # 0 other, 1 permanent, 2 visible flood, 3 invisible, 4 ignore
    cat[valid & (y == 1)] = 1
    cat[flood & visible] = 2
    cat[invis] = 3
    cat[~valid] = 4
    return s, cat


def lonlat_center(tif) -> tuple[float, float, int, tuple]:
    import rasterio
    from rasterio.warp import transform
    with rasterio.open(tif) as src:
        b, crs = src.bounds, src.crs
    cx, cy = (b.left + b.right) / 2, (b.bottom + b.top) / 2
    lon, lat = transform(crs, "EPSG:4326", [cx], [cy])
    return lon[0], lat[0], crs.to_epsg() or 0, (b.left, b.bottom, b.right, b.top)


# ------------------------------------------------------------------ Sentinel-2 (GEE)
def s2_thumbs(ee, bounds, epsg, post_local: datetime, days: int, utc_offset_h: float):
    """Closest least-cloudy Sentinel-2 L2A day within +-days; returns (true, false, offset_days, cloud) or None."""
    import requests
    from PIL import Image
    geom = ee.Geometry.Rectangle(list(bounds), proj=f"EPSG:{epsg}", geodesic=False)
    t0 = post_local - timedelta(hours=utc_offset_h)              # UTC (naive)
    utc = lambda ms: datetime.fromtimestamp(ms / 1000, tz=timezone.utc).replace(tzinfo=None)
    col = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(geom)
           .filterDate((t0 - timedelta(days=days)).strftime("%Y-%m-%d"), (t0 + timedelta(days=days + 1)).strftime("%Y-%m-%d")))
    times = sorted(set(col.aggregate_array("system:time_start").getInfo()))
    best = None
    for day in sorted({utc(t).date() for t in times}):
        img = col.filterDate(str(day), str(day + timedelta(days=1))).mosaic()
        scl = img.select("SCL")
        st = ee.Image.cat(scl.remap([3, 8, 9, 10], [1, 1, 1, 1], 0).rename("cloud"), scl.mask().rename("cov")).reduceRegion(
            ee.Reducer.mean(), geom, scale=200, bestEffort=True).getInfo()
        cov = (st.get("cov") or 0)
        cloud = st.get("cloud") if st.get("cloud") is not None else 1.0
        tday = [t for t in times if utc(t).date() == day][0]
        off = (utc(tday) - t0).total_seconds() / 86400
        score = (cov < 0.5, round(cloud, 1), abs(off))
        if best is None or score < best[0]:
            best = (score, img, off, cloud, cov)
    if best is None:
        return None
    _, img, off, cloud, cov = best

    def thumb(bands, vmax):
        url = img.visualize(bands=bands, min=0, max=vmax, gamma=1.1).getThumbURL(
            {"region": geom, "dimensions": DISPLAY, "crs": f"EPSG:{epsg}", "format": "png"})
        r = requests.get(url, timeout=120); r.raise_for_status()
        return np.asarray(Image.open(io.BytesIO(r.content)).convert("RGB").resize((DISPLAY, DISPLAY)))
    return thumb(["B4", "B3", "B2"], 2500), thumb(["B12", "B8", "B4"], 4000), off, cloud, cov


# ------------------------------------------------------------------ figure
def make_figure(wid, d, y, cat, stats, s2, path, step):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    post, pre = block(d["post_VV"], step), block(d["pre_VV"], step)
    diff = block(d["diff_VV"], step)
    ys, cs, wc = block(y, step, "sub"), block(cat, step, "sub"), block(d["worldcover"], step, "sub")
    fig, ax = plt.subplots(2, 4, figsize=(16, 8.8), dpi=DISPLAY / 4, layout="constrained")
    gray = dict(cmap="gray", vmin=-25, vmax=0, interpolation="nearest")
    ax[0, 0].imshow(post, **gray); ax[0, 0].set_title("post VV (dB, -25..0)")
    ax[0, 1].imshow(pre, **gray); ax[0, 1].set_title("pre VV (dB, -25..0)")
    ax[0, 2].imshow(diff, cmap="RdBu", vmin=-10, vmax=10, interpolation="nearest")
    ax[0, 2].set_title("change post - pre VV (red = darker, -10..+10 dB)")
    # label on post
    ax[1, 0].imshow(post, **gray)
    ov = np.zeros(ys.shape + (4,))
    ov[ys == 2] = (0.95, 0.45, 0.05, 0.5); ov[ys == 1] = (0.1, 0.35, 0.85, 0.5); ov[ys == 255] = (1, 1, 1, 0.6)
    ax[1, 0].imshow(ov, interpolation="nearest"); ax[1, 0].set_title("label on post VV (orange flood, blue permanent)")
    if s2 is not None:
        tc, fc, off, cloud, cov = s2
        ax[0, 3].imshow(tc); ax[0, 3].set_title(f"Sentinel-2 true colour ({off:+.1f} d, cloud {cloud:.0%})")
        ax[1, 1].imshow(fc)
        ax[1, 1].contour(np.linspace(0, DISPLAY - 1, ys.shape[1]), np.linspace(0, DISPLAY - 1, ys.shape[0]),
                         (ys == 2).astype(float), levels=[0.5], colors="yellow", linewidths=0.6)
        ax[1, 1].set_title("S2 false colour B12/B8/B4 + flood label outline")
    else:
        for a, t in ((ax[0, 3], "Sentinel-2: none within +-3 days"), (ax[1, 1], "Sentinel-2: none")):
            a.imshow(np.full((8, 8), 0.85), cmap="gray", vmin=0, vmax=1); a.set_title(t)
    cmap = ListedColormap(["#d9d9d9", "#2171b5", "#41ab5d", "#e31a1c", "#ffffff"])
    ax[1, 2].imshow(cs, cmap=cmap, vmin=-0.5, vmax=4.5, interpolation="nearest")
    ax[1, 2].set_title("flood: green SAR-visible / RED SAR-invisible")
    ax[1, 2].legend(handles=[Patch(color=c, label=l) for c, l in zip(["#2171b5", "#41ab5d", "#e31a1c"],
                    ["permanent", "flood, SAR sees water", "flood, NO SAR water signal"])],
                    loc="lower left", fontsize=6.5, framealpha=0.85)
    codes = sorted(WC_COLORS)
    lut = np.zeros(256, np.uint8); lut[codes] = np.arange(len(codes))
    ax[1, 3].imshow(lut[np.clip(wc, 0, 255).astype(int)], cmap=ListedColormap([WC_COLORS[c] for c in codes]),
                    vmin=-0.5, vmax=len(codes) - 0.5, interpolation="nearest")
    present = [c for c in codes if (wc == c).mean() > 0.01 and c in WC_NAMES]
    ax[1, 3].legend(handles=[Patch(color=WC_COLORS[c], label=WC_NAMES[c]) for c in present], loc="lower left",
                    fontsize=6.5, framealpha=0.85, ncol=2)
    ax[1, 3].set_title("ESA WorldCover")
    for a in ax.flat:
        a.set_xticks([]); a.set_yticks([]); a.title.set_fontsize(8.5)
    inv = stats["invisible_frac_of_flood"]
    fig.suptitle(f"{wid}  |  flood labelled {stats['flood_frac']:.1%}  |  SAR-invisible flood "
                 f"{'n/a' if np.isnan(inv) else f'{inv:.0%}'}  |  fallback pre image {stats['fallback_pre_frac']:.0%}",
                 fontsize=11)
    fig.savefig(path, format="jpg", pil_kwargs={"quality": 85}); plt.close(fig)


# ------------------------------------------------------------------ html
def write_html(review_dir: Path, items: list[dict]):
    qhtml = []
    for key, q, opts in QUESTIONS:
        radios = "".join(f'<label><input type="radio" name="{key}" value="{c}"> {html.escape(l)}</label>' for c, l in opts)
        qhtml.append(f'<div class="q"><div class="qt">{html.escape(q)}</div>{radios}</div>')
    page = f"""<!DOCTYPE html><html lang="th"><head><meta charset="utf-8"><title>Visual check of flood labels</title>
<style>body{{font-family:system-ui,sans-serif;margin:0;display:flex;height:100vh}}#img{{flex:1;overflow:auto;background:#222}}
#img img{{width:100%;cursor:zoom-in}}#side{{width:390px;padding:12px 16px;overflow:auto;border-left:1px solid #ccc}}
.q{{margin:10px 0}}.qt{{font-weight:600;margin-bottom:4px}}label{{display:block;margin:2px 0 2px 8px}}
textarea{{width:100%;height:60px}}button{{margin:4px 4px 4px 0;padding:6px 10px}}#prog{{color:#555}}
.help{{font-size:13px;color:#444;background:#f5f5f5;padding:8px;border-radius:6px}}</style></head><body>
<div id="img"><a id="full" target="_blank"><img id="pic"></a></div>
<div id="side"><h3 id="wid"></h3><div id="prog"></div>
<p><a id="gmaps" target="_blank">เปิด Google Maps (ภาพดาวเทียมความละเอียดสูง) ที่จุดกึ่งกลาง window</a></p>
<p id="vhrow"><button id="vhbtn" onclick="toggleVH()">สลับดูภาพ VH</button> <a id="vhlink" target="_blank">เปิดภาพ VH ในแท็บใหม่</a></p>
{''.join(qhtml)}
<div class="q"><div class="qt">หมายเหตุ</div><textarea id="note"></textarea></div>
<button onclick="go(-1)">&larr; ก่อนหน้า</button><button onclick="go(1)">ถัดไป &rarr;</button>
<button onclick="nextTodo()">ไปข้อที่ยังไม่ตอบ</button><button onclick="exportCsv()">ดาวน์โหลดคำตอบ (CSV)</button>
<p class="help">คำตอบบันทึกอัตโนมัติในเบราว์เซอร์นี้ (ปิดแล้วเปิดใหม่ได้) แต่ให้กด "ดาวน์โหลดคำตอบ" เป็นระยะเพื่อสำรองไว้
คลิกที่ภาพเพื่อเปิดขนาดเต็ม คีย์ลัด: ลูกศรซ้าย/ขวา = เปลี่ยน window</p></div>
<script>
const ITEMS={json.dumps(items)};const KEYS={json.dumps([k for k, _, _ in QUESTIONS])};
const STORE="vc_answers_v1";let A={{}};try{{A=JSON.parse(localStorage.getItem(STORE)||"{{}}")}}catch(e){{}}
let i=0,vh=false;
function toggleVH(){{const it=ITEMS[i];if(!it.vh)return;vh=!vh;const src=vh?it.vh:it.img;
document.getElementById("pic").src=src;document.getElementById("full").href=src;
document.getElementById("vhbtn").textContent=vh?"กลับไปภาพหลัก (VV)":"สลับดูภาพ VH"}}
function save(){{const id=ITEMS[i].id;const r={{}};KEYS.forEach(k=>{{const e=document.querySelector('input[name="'+k+'"]:checked');r[k]=e?e.value:""}});
r.note=document.getElementById("note").value;A[id]=r;try{{localStorage.setItem(STORE,JSON.stringify(A))}}catch(e){{}};prog()}}
function done(id){{const r=A[id];return r&&KEYS.every(k=>r[k])}}
function prog(){{document.getElementById("prog").textContent="ตอบครบแล้ว "+ITEMS.filter(x=>done(x.id)).length+" / "+ITEMS.length+" window"}}
function show(){{const it=ITEMS[i];document.getElementById("wid").textContent=it.id+"  ("+(i+1)+"/"+ITEMS.length+")";
vh=false;document.getElementById("pic").src=it.img;document.getElementById("full").href=it.img;document.getElementById("gmaps").href=it.gmaps;
document.getElementById("vhrow").style.display=it.vh?"":"none";if(it.vh){{document.getElementById("vhlink").href=it.vh;
document.getElementById("vhbtn").textContent="สลับดูภาพ VH"}}
const r=A[it.id]||{{}};KEYS.forEach(k=>document.querySelectorAll('input[name="'+k+'"]').forEach(e=>e.checked=(e.value===r[k])));
document.getElementById("note").value=r.note||"";prog();document.getElementById("img").scrollTop=0}}
function go(d){{save();i=(i+d+ITEMS.length)%ITEMS.length;show()}}
function nextTodo(){{save();for(let k=1;k<=ITEMS.length;k++){{const j=(i+k)%ITEMS.length;if(!done(ITEMS[j].id)){{i=j;show();return}}}}alert("ตอบครบทุก window แล้ว")}}
function exportCsv(){{save();const q=s=>'"'+String(s).replace(/"/g,'""')+'"';let out="window_id,"+KEYS.join(",")+",note\\n";
ITEMS.forEach(it=>{{const r=A[it.id]||{{}};out+=[it.id].concat(KEYS.map(k=>r[k]||"")).map(q).join(",")+","+q(r.note||"")+"\\n"}});
const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([out],{{type:"text/csv"}}));a.download="visual_check_answers.csv";a.click()}}
document.querySelectorAll("input").forEach(e=>e.addEventListener("change",save));document.getElementById("note").addEventListener("input",save);
document.addEventListener("keydown",e=>{{if(e.target.tagName==="TEXTAREA")return;if(e.key==="ArrowRight")go(1);if(e.key==="ArrowLeft")go(-1)}});
show();
</script></body></html>"""
    (review_dir / "review.html").write_text(page, encoding="utf-8")


def review_items(out_dir: Path) -> list[dict]:
    """Page items in review_key order; adds the VH image when `vh` has made it."""
    key = pd.read_csv(out_dir / "review_key.csv", dtype=str)
    st = pd.read_csv(out_dir / "window_stats.csv").set_index("window_id")
    img = out_dir / "review" / "img"
    items = []
    for w in key.window_id:
        if w not in st.index or not (img / f"{w}.jpg").exists():
            continue
        it = {"id": w, "img": f"img/{w}.jpg",
              "gmaps": f"https://www.google.com/maps/@{st.loc[w, 'lat']:.5f},{st.loc[w, 'lon']:.5f},13z/data=!3m1!1e3"}
        if (img / f"{w}_vh.jpg").exists():
            it["vh"] = f"img/{w}_vh.jpg"
        items.append(it)
    return items


# ------------------------------------------------------------------ commands
def build(args, cfg, stacks: Path, out_dir: Path, manifest: Path, events: Path, use_s2: bool, prefix: str = "W") -> int:
    import rasterio
    man = pd.read_csv(manifest, dtype=str).fillna("")
    ev = pd.read_csv(events, dtype=str).fillna("").set_index("aoi_id")
    rng = np.random.default_rng(20261211)
    order = rng.permutation(len(man))
    key = man.iloc[order][["name", "aoi_id", "split", "label_quality"]].reset_index(drop=True)
    key.insert(0, "window_id", [f"{prefix}{i + 1:03d}" for i in range(len(key))])
    review_dir = out_dir / "review"; (review_dir / "img").mkdir(parents=True, exist_ok=True)
    key.to_csv(out_dir / "review_key.csv", index=False)
    stats_path = out_dir / "window_stats.csv"
    done = pd.read_csv(stats_path) if stats_path.exists() else pd.DataFrame()
    params = d09.find_params(cfg)
    t_water = float(params.get("change_t_water_db", -15.0))
    utc_off = float(cfg["sentinel1"].get("local_utc_offset_hours", 7))
    ee = None
    if use_s2:
        try:
            import ee as _ee
            _ee.Initialize(project=cfg["project"]["gee_project"]); ee = _ee
        except Exception as e:  # noqa: BLE001
            print(f"[warn] Earth Engine not available ({e}); building without Sentinel-2. "
                  "In Colab run ee.Authenticate() first, or pass --no-s2.")
    rows = done.to_dict("records") if len(done) else []
    finished = set(done.window_id) if len(done) else set()
    n_new = 0
    for k in key.itertuples(index=False):
        img_path = review_dir / "img" / f"{k.window_id}.jpg"
        if k.window_id in finished and img_path.exists():
            continue
        if args.limit and n_new >= args.limit:
            break
        st, lb = stacks / f"{k.name}.tif", stacks / f"{k.name}_label.tif"
        if not (st.exists() and lb.exists()):
            print(f"[missing] {k.window_id}: {st.name}"); continue
        with rasterio.open(st) as s, rasterio.open(lb) as l:
            x, y = s.read(), l.read(1)
        d = decode(x, cfg["export"]["bands"], cfg["export"])
        stats, cat = window_stats(d, y, t_water, -3.0)
        lon, lat, epsg, bounds = lonlat_center(st)
        s2 = None
        if ee is not None and k.aoi_id in ev.index and ev.loc[k.aoi_id, "post_scene_local"]:
            try:
                post_local = datetime.strptime(ev.loc[k.aoi_id, "post_scene_local"], "%Y-%m-%d %H:%M")
                s2 = s2_thumbs(ee, bounds, epsg, post_local, args.days, utc_off)
            except Exception as e:  # noqa: BLE001
                print(f"[warn] {k.window_id}: Sentinel-2 failed ({str(e)[:120]})")
        step = max(1, y.shape[0] // DISPLAY)
        make_figure(k.window_id, d, y, cat, stats, s2, img_path, step)
        rows = [r for r in rows if r["window_id"] != k.window_id]
        rows.append({"window_id": k.window_id, "lon": lon, "lat": lat, **stats,
                     "s2_offset_days": s2[2] if s2 else np.nan, "s2_cloud": s2[3] if s2 else np.nan})
        pd.DataFrame(rows).to_csv(stats_path, index=False)       # incremental: survives a disconnect
        n_new += 1
        print(f"{k.window_id} done ({len(rows)}/{len(key)})" + ("" if s2 else "  [no S2]"))
    items = review_items(out_dir) if rows else []
    write_html(review_dir, items)
    shutil.make_archive(str(out_dir / "review_bundle"), "zip", review_dir)
    print(f"\n{len(items)}/{len(key)} windows ready. Download {out_dir / 'review_bundle.zip'}, unzip, open review.html.")
    print(f"Do NOT open {out_dir / 'review_key.csv'} before the review is finished.")
    return 0


def summarize(answers_csv: Path, out_dir: Path, exclude_out: Path | None = None) -> int:
    a = pd.read_csv(answers_csv, dtype=str).fillna("")
    key = pd.read_csv(out_dir / "review_key.csv", dtype=str)
    st = pd.read_csv(out_dir / "window_stats.csv")
    df = key.merge(a, on="window_id", how="left").merge(st, on="window_id", how="left")
    df["answered"] = df[[k for k, _, _ in QUESTIONS]].fillna("").ne("").all(axis=1)
    df.to_csv(out_dir / "summary_by_window.csv", index=False)
    tabs = {}
    for by in (["split"], ["split", "aoi_id"]):
        rows = []
        for g, s in df[df.answered].groupby(by):
            r = dict(zip(by, g if isinstance(g, tuple) else (g,)))
            r["n_windows"] = len(s)
            for k, _, opts in QUESTIONS:
                for c, _ in opts:
                    r[f"{k}={c}"] = (s[k] == c).mean()
            r["invisible_frac_of_flood_mean"] = s.invisible_frac_of_flood.mean()
            rows.append(r)
        tabs["_".join(by)] = pd.DataFrame(rows)
    tabs["split"].to_csv(out_dir / "summary_by_split.csv", index=False)
    tabs["split_aoi_id"].to_csv(out_dir / "summary_by_aoi.csv", index=False)
    show = ["split", "n_windows", "verdict=good", "verdict=minor", "verdict=major", "over=major", "under=major",
            "s2=water", "s2=dry", "s2=cloud"]
    print(tabs["split"][[c for c in show if c in tabs["split"]]].round(2).to_string(index=False))
    print(f"\nanswered {int(df.answered.sum())}/{len(df)} windows")
    # v2: every v1 window (old train, val AND test) is in the CV pool, so all of them can be excluded;
    # the v2 TEST is never reviewed here and its labels are never changed (DESIGN rows 26, 41)
    excl = df[df.answered & (df.verdict == "major")]
    if exclude_out is not None:                    # read by scripts/12_cv_v2.py (DESIGN rows 26, 41)
        excl[["window_id", "name", "aoi_id", "split", "over", "under", "note"]].to_csv(exclude_out, index=False)
        print(f"\nSaved exclusion list ({len(excl)} windows) -> {exclude_out}")
    print("\nPOOL windows rated 'major' (wrong part >= ~1 % of the window; excluded from v2 CV):")
    print(excl[["window_id", "name", "split", "over", "under", "align", "note"]].to_string(index=False) if len(excl) else "  none")
    print(f"\nSaved {out_dir}/summary_by_window.csv, summary_by_split.csv, summary_by_aoi.csv")
    return 0


# ------------------------------------------------------------------ VH supplement (added after the first review pass)
VH_DARK_DB, VH_DARKEN_DB = -22.0, -3.0   # my pick: between train median post_VH of flood (-27) and other land (-16)


def make_vh_figure(wid, d, y, t_water, t_darken, path, step):
    """6 panels: post VH | pre VH | change VH / label on post VH | flood split by VV only | by VV OR VH."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    valid = y != 255
    flood = valid & (y == 2)
    vis_vv = (d["post_VV"] < t_water) | (d["diff_VV"] < t_darken)
    vis_vh = (d["post_VH"] < VH_DARK_DB) | (d["diff_VH"] < VH_DARKEN_DB)
    def cat(vis):
        c = np.zeros(y.shape, np.uint8); c[valid & (y == 1)] = 1; c[flood & vis] = 2; c[flood & ~vis] = 3; c[~valid] = 4
        return c
    c_vv, c_any = cat(vis_vv), cat(vis_vv | vis_vh)
    n = max(int(flood.sum()), 1)
    st = {"window_id": wid, "flood_frac": flood.sum() / max(valid.sum(), 1),
          "invisible_frac_vv": float((flood & ~vis_vv).sum() / n) if flood.any() else np.nan,
          "invisible_frac_vv_or_vh": float((flood & ~(vis_vv | vis_vh)).sum() / n) if flood.any() else np.nan,
          "seen_by_vh_only_frac": float((flood & ~vis_vv & vis_vh).sum() / n) if flood.any() else np.nan}
    post, pre, diff = (block(d[k], step) for k in ("post_VH", "pre_VH", "diff_VH"))
    ys = block(y, step, "sub")
    fig, ax = plt.subplots(2, 3, figsize=(12, 8.8), dpi=DISPLAY / 4, layout="constrained")
    gray = dict(cmap="gray", vmin=-30, vmax=-5, interpolation="nearest")
    ax[0, 0].imshow(post, **gray); ax[0, 0].set_title("post VH (dB, -30..-5)")
    ax[0, 1].imshow(pre, **gray); ax[0, 1].set_title("pre VH (dB, -30..-5)")
    ax[0, 2].imshow(diff, cmap="RdBu", vmin=-10, vmax=10, interpolation="nearest")
    ax[0, 2].set_title("change post - pre VH (red = darker, -10..+10 dB)")
    ax[1, 0].imshow(post, **gray)
    ov = np.zeros(ys.shape + (4,))
    ov[ys == 2] = (0.95, 0.45, 0.05, 0.5); ov[ys == 1] = (0.1, 0.35, 0.85, 0.5); ov[ys == 255] = (1, 1, 1, 0.6)
    ax[1, 0].imshow(ov, interpolation="nearest"); ax[1, 0].set_title("label on post VH (orange flood, blue permanent)")
    cmap = ListedColormap(["#d9d9d9", "#2171b5", "#41ab5d", "#e31a1c", "#ffffff"])
    fmt = lambda v: "n/a" if np.isnan(v) else f"{v:.0%}"
    ax[1, 1].imshow(block(c_vv, step, "sub"), cmap=cmap, vmin=-0.5, vmax=4.5, interpolation="nearest")
    ax[1, 1].set_title(f"VV only: red = no water signal ({fmt(st['invisible_frac_vv'])})")
    ax[1, 2].imshow(block(c_any, step, "sub"), cmap=cmap, vmin=-0.5, vmax=4.5, interpolation="nearest")
    ax[1, 2].set_title(f"VV or VH: red = no water signal ({fmt(st['invisible_frac_vv_or_vh'])})")
    ax[1, 2].legend(handles=[Patch(color=c, label=l) for c, l in zip(["#2171b5", "#41ab5d", "#e31a1c"],
                    ["permanent", "flood, SAR sees water", "flood, NO SAR water signal"])],
                    loc="lower left", fontsize=6.5, framealpha=0.85)
    for a in ax.flat:
        a.set_xticks([]); a.set_yticks([]); a.title.set_fontsize(8.5)
    fig.suptitle(f"{wid} (VH)  |  flood labelled {st['flood_frac']:.1%}  |  VH dark < {VH_DARK_DB:g} dB, "
                 f"darkened < {VH_DARKEN_DB:g} dB  |  seen by VH only {fmt(st['seen_by_vh_only_frac'])}", fontsize=10)
    fig.savefig(path, format="jpg", pil_kwargs={"quality": 85}); plt.close(fig)
    return st


def build_vh(cfg, stacks: Path, out_dir: Path) -> int:
    """VH supplement for every window in review_key.csv: img/W###_vh.jpg, vh_stats.csv, vh_bundle.zip.
    Leaves review.html and the main images untouched (window ids and answers stay valid)."""
    import rasterio
    import zipfile
    key = pd.read_csv(out_dir / "review_key.csv", dtype=str)
    img_dir = out_dir / "review" / "img"; img_dir.mkdir(parents=True, exist_ok=True)
    t_water = float(d09.find_params(cfg).get("change_t_water_db", -15.0))
    stats_path = out_dir / "vh_stats.csv"
    rows = pd.read_csv(stats_path).to_dict("records") if stats_path.exists() else []
    done = {r["window_id"] for r in rows}
    for k in key.itertuples(index=False):
        out = img_dir / f"{k.window_id}_vh.jpg"
        if k.window_id in done and out.exists():
            continue
        st, lb = stacks / f"{k.name}.tif", stacks / f"{k.name}_label.tif"
        if not (st.exists() and lb.exists()):
            print(f"[missing] {k.window_id}"); continue
        with rasterio.open(st) as s, rasterio.open(lb) as l:
            x, y = s.read(), l.read(1)
        d = decode(x, cfg["export"]["bands"], cfg["export"])
        rows = [r for r in rows if r["window_id"] != k.window_id]
        rows.append(make_vh_figure(k.window_id, d, y, t_water, -3.0, out, max(1, y.shape[0] // DISPLAY)))
        pd.DataFrame(rows).to_csv(stats_path, index=False)
        print(f"{k.window_id}_vh done ({len(rows)}/{len(key)})")
    with zipfile.ZipFile(out_dir / "vh_bundle.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(img_dir.glob("*_vh.jpg")):
            z.write(f, f"img/{f.name}")
        z.write(stats_path, "vh_stats.csv")
    if (out_dir / "window_stats.csv").exists():        # one bundle with the VH toggle in review.html
        write_html(out_dir / "review", review_items(out_dir))
        shutil.copy(stats_path, out_dir / "review" / "vh_stats.csv")
        shutil.make_archive(str(out_dir / "review_bundle"), "zip", out_dir / "review")
    print(f"\n{len(rows)}/{len(key)} VH images. Download {out_dir / 'review_bundle.zip'} "
          "(main + VH images, review.html has a VH button)")
    return 0


def main(argv=None, stacks=None, out_dir=None, manifest=None, events=None, exclude_out=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--no-s2", action="store_true")
    b.add_argument("--limit", type=int, default=0, help="build at most N new windows this run (0 = all)")
    b.add_argument("--days", type=int, default=3, help="Sentinel-2 search window +- days around the SAR post scene")
    sub.add_parser("vh", help="VH supplement images for every window (no Earth Engine)")
    s = sub.add_parser("summarize")
    s.add_argument("answers", type=Path)
    for sp in (b, sub.choices["vh"], s):
        sp.add_argument("--tag", default="", help="window set: '' = v1 windows, _v2pool = new pool windows (ids P###)")
    args = ap.parse_args(argv)
    cfg = load_config()
    drive = Path(cfg["project"]["drive_root"])
    tag = args.tag
    out_dir = out_dir or drive / "outputs" / f"visual_check{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.cmd == "summarize":
        if tag == "_v2test":
            raise SystemExit("the v2 test is never reviewed or excluded (DESIGN row 36)")
        excl_name = f"visual_check{tag}_exclude.csv"
        return summarize(args.answers, out_dir, exclude_out or ROOT / cfg["paths"]["outputs"] / excl_name)
    stacks = stacks or drive.parent / (cfg["project"]["gee_export_folder"] + tag)
    if args.cmd == "vh":
        return build_vh(cfg, stacks, out_dir)
    manifest = manifest or ROOT / cfg["paths"]["outputs"] / f"phase2{tag}_manifest.csv"
    events = events or (ROOT / "configs" / "events_v2.csv" if tag else ROOT / cfg["paths"]["events_csv"])
    return build(args, cfg, stacks, out_dir, manifest, events, use_s2=not args.no_s2, prefix="P" if tag else "W")


if __name__ == "__main__":
    raise SystemExit(main())

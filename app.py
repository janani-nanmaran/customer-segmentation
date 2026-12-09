import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Wedge
from matplotlib.colors import to_rgb
from sklearn.cluster import kmeans_plusplus
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score
import streamlit as st

st.set_page_config(
    page_title="Customer Analytics: RFM & K-Means",
    page_icon="📊",
    layout="wide",
)

W, H = 1280, 720
BG, CARD, INK, MUTE, LINE = "#0a0e1a", "#141b2f", "#e9edf7", "#8d96ab", "#2a3452"
G, B, R, Y, P = "#2ee59d", "#4c8dff", "#ff5d6c", "#ffb62e", "#9a7bff"
DON = [G, B, R, Y, "#35c9e8", P, "#ff8fb1", "#b6c2d9"]
PAL = [R, Y, MUTE, B, G]
CHC = [G, B, R, Y, P, "#35c9e8"]

CNAME = [
    "Light Users",
    "High-Value Core",
    "Lapsed Spenders",
    "Active Regulars",
    "Never Activated",
]
CCOL = [Y, G, R, B, P]
SEGCOL = {
    "Champions": G,
    "Loyal Customers": B,
    "At Risk (High Value)": R,
    "Needs Attention": Y,
    "Potential Loyalists": B,
    "Hibernating": P,
    "Lost / Dormant": R,
    "New / Promising": Y,
}
PB = [
    ("Protect", "Champions", 1132, "Premium card and wealth offers, early access", G),
    ("Grow", "Loyal & Potential Loyalists", 962, "Cross-sell Savings Plus and cards", B),
    ("Win back", "At Risk (High Value)", 372, "RM call plus cashback on next UPI payments", R),
    ("Activate", "New / Promising", 522, "First-30-day nudges, KYC, first card swipe", Y),
    ("Re-engage", "Needs Attention & Hibernating", 1398, "Low-cost push, email, bill-pay reminders", P),
    ("Sunset", "Lost / Dormant", 614, "One last reactivation test, then suppress", R),
]
CODE = [
    ("import pandas as pd, numpy as np", P),
    ("from sklearn.cluster import KMeans", P),
    ("from sklearn.preprocessing import StandardScaler", P),
    ("", INK),
    ('df  = pd.read_csv("customer_rfm_features.csv")      # 5,000 customers', INK),
    ('rfm = df[["recency_days", "frequency", "monetary"]]', INK),
    ("Z   = StandardScaler().fit_transform(np.log1p(rfm))", INK),
    ("km  = KMeans(n_clusters=5, n_init=10, random_state=42).fit(Z)", INK),
    ('df["kmeans_cluster"] = km.labels_', INK),
]

ease = lambda x: 1 - (1 - np.clip(x, 0, 1)) ** 3
sg = lambda t, a, b: float(np.clip((t - a) / (b - a), 0, 1))
fmt = lambda v, d=0: f"{v:,.{d}f}"

_yy, _xx = np.mgrid[-1:1:120j, -1:1:120j]
_glow = np.exp(-(_xx ** 2 + _yy ** 2) * 3.2)


@st.cache_data
def load_and_analyze(csv_source):
    df = pd.read_csv(csv_source)
    X = np.log1p(df[["recency_days", "frequency", "monetary"]].values)
    sc = StandardScaler().fit(X)
    Z = sc.transform(X)

    def lloyd(seed):
        c, _ = kmeans_plusplus(Z, 5, random_state=seed)
        steps = []
        prev = None
        while True:
            d = ((Z[:, None, :] - c[None]) ** 2).sum(2)
            lab = d.argmin(1)
            inertia = d.min(1).sum()
            new = np.array([Z[lab == k].mean(0) if (lab == k).any() else c[k] for k in range(5)])
            steps.append((c.copy(), lab, inertia, new))
            if prev is not None and (lab == prev).all():
                break
            prev = lab
            c = new
            if len(steps) > 40:
                break
        return steps

    steps = lloyd(0)
    for seed in range(60):
        candidate = lloyd(seed)
        fin = candidate[-1][1]
        if adjusted_rand_score(df["kmeans_cluster"], fin) > 0.999 and 7 <= len(candidate) <= 13:
            steps = candidate
            break

    fin_labels = steps[-1][1]
    cmap = {k: int(pd.Series(df["kmeans_cluster"][fin_labels == k]).mode()[0]) for k in range(5)}
    n_total = len(df)
    total_spend = float(df["monetary"].sum())

    seg = df.groupby("rfm_segment").agg(n=("customer_id", "count"), sp=("monetary", "sum"))
    seg["pc"] = seg["n"] / n_total * 100
    seg["ps"] = seg["sp"] / total_spend * 100
    seg = seg.sort_values("ps", ascending=False)

    cl = df.groupby("kmeans_cluster").agg(
        n=("customer_id", "count"),
        rec=("recency_days", "mean"),
        fr=("frequency", "mean"),
        sp=("monetary", "mean"),
    )

    ms = np.sort(df["monetary"].values)[::-1]
    cum = np.cumsum(ms) / ms.sum() * 100
    xx = np.arange(1, n_total + 1) / n_total * 100

    hm = pd.crosstab(df["R_score"], df["F_score"]).reindex(
        index=[5, 4, 3, 2, 1], columns=[1, 2, 3, 4, 5], fill_value=0
    )

    ib = ["<3L", "3-6L", "6-12L", "12-25L", "25L+"]
    inc_mean = df.groupby("income_band")["monetary"].mean().reindex(ib)
    inc_share = df["income_band"].value_counts(normalize=True).reindex(ib) * 100

    sm = pd.to_datetime(df["signup_date"]).dt.to_period("M").value_counts().sort_index()
    sm = sm.reindex(pd.period_range(sm.index.min(), sm.index.max(), freq="M"), fill_value=0)

    return {
        "df": df,
        "X": X,
        "sc": sc,
        "Z": Z,
        "steps": steps,
        "fin_labels": fin_labels,
        "cmap": cmap,
        "n_total": n_total,
        "total_spend": total_spend,
        "seg": seg,
        "cl": cl,
        "cum": cum,
        "xx": xx,
        "hm": hm,
        "ib": ib,
        "inc_mean": inc_mean,
        "inc_share": inc_share,
        "sm": sm,
    }


def newfig():
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    return fig, ax


def T(ax, x, y, s, size=16, c=INK, w="normal", ha="left", a=1.0, mono=False, va="baseline"):
    ax.text(
        x,
        y,
        s,
        fontsize=size,
        color=c,
        fontweight=w,
        ha=ha,
        va=va,
        alpha=float(np.clip(a, 0, 1)),
        family="monospace" if mono else "DejaVu Sans",
    )


def box(ax, x, y, w, h, fc=CARD, ec=LINE, a=1.0, r=18, lw=1.2):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0,rounding_size={r}",
            fc=fc,
            ec=ec,
            lw=lw,
            alpha=a,
        )
    )


def glow(ax, t):
    for col, cx, cy, ph in ((G, 160, 120, 0), (B, 1120, 90, 2), (P, 700, 700, 4)):
        rgba = np.zeros((120, 120, 4))
        rgba[..., :3] = to_rgb(col)
        rgba[..., 3] = _glow * 0.22
        ox, oy = 50 * np.sin(t * 0.8 + ph), 35 * np.cos(t * 0.7 + ph)
        ax.imshow(
            rgba,
            extent=(cx + ox - 380, cx + ox + 380, cy + oy + 380, cy + oy - 380),
            zorder=0,
            aspect="auto",
        )
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)


def heading(ax, title, sub, t, a=0):
    k = ease(sg(t, a, a + 0.12))
    T(ax, 50, 78 - 14 * (1 - k), title, 30, INK, "bold", a=k)
    T(ax, 52, 108, sub, 14, MUTE, a=k)


def finish(fig, ax, t):
    a = max(1 - t / 0.06, (t - 0.94) / 0.06, 0)
    if a > 0:
        ax.add_patch(plt.Rectangle((0, 0), W, H, fc=BG, ec="none", alpha=min(a, 1), zorder=50))
    return fig


def style(a):
    a.set_facecolor(CARD)
    for s in a.spines.values():
        s.set_visible(False)
    a.tick_params(colors=MUTE, labelsize=9, length=0)


def axpx(fig, x, y, w, h):
    a = fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])
    style(a)
    return a


def render_scene(scene_id, t, data):
    df = data["df"]
    seg = data["seg"]
    cl = data["cl"]
    n_total = data["n_total"]
    X = data["X"]
    sc = data["sc"]
    steps = data["steps"]
    fin_labels = data["fin_labels"]
    cmap = data["cmap"]
    cen_col = lambda k: CCOL[cmap[k]]

    if scene_id == 1:
        fig, ax = newfig()
        glow(ax, t * 4)
        T(ax, 640, 190, "CUSTOMER ANALYTICS CASE STUDY", 14, G, "bold", "center", a=ease(sg(t, 0.02, 0.2)))
        k = ease(sg(t, 0.1, 0.35))
        T(ax, 640, 290 + 24 * (1 - k), "Know Your Customer.", 56, INK, "bold", "center", a=k)
        k = ease(sg(t, 0.2, 0.45))
        T(ax, 640, 365 + 24 * (1 - k), "Grow Your Bank.", 56, G, "bold", "center", a=k)
        T(ax, 640, 420, f"Python  ·  RFM  ·  K-Means  on {n_total:,} digital banking customers", 17, MUTE, ha="center", a=ease(sg(t, 0.35, 0.55)))
        champ = seg.loc["Champions"]
        items = [
            ("customers profiled", n_total, 0, ""),
            ("clean transactions", df["frequency"].sum(), 0, ""),
            ("are Champions", champ["pc"], 1, "%"),
            ("of total spend", champ["ps"], 1, "%"),
        ]
        for i, (lab, v, d, suf) in enumerate(items):
            x = 90 + i * 280
            k = ease(sg(t, 0.5 + i * 0.07, 0.7 + i * 0.07))
            y = 500 + 30 * (1 - k)
            box(ax, x, y, 250, 120, a=k)
            T(ax, x + 125, y + 62, fmt(v * ease(sg(t, 0.55 + i * 0.07, 0.95)), d) + suf, 30, INK, "bold", "center", a=k)
            T(ax, x + 125, y + 94, lab, 12, MUTE, ha="center", a=k)
        return finish(fig, ax, t)

    if scene_id == 2:
        fig, ax = newfig()
        glow(ax, t * 4)
        heading(ax, "Built in Python", "pandas for the data, scikit-learn for the clusters", t)
        box(ax, 50, 140, 800, 460, fc="#0d1424")
        for i, c in enumerate((R, Y, G)):
            ax.add_patch(plt.Circle((82 + i * 24, 168), 6, fc=c, ec="none"))
        n_chars = int(sum(len(l) for l, _ in CODE) * ease(sg(t, 0.08, 0.78)))
        y = 218
        for l, c in CODE:
            shown = l[: max(0, min(len(l), n_chars))]
            n_chars -= len(l)
            T(ax, 78, y, shown, 13.5, c if not l.startswith("df  =") else INK, mono=True)
            if 0 < n_chars + len(l) and n_chars <= 0 and int(t * 6) % 2 == 0:
                T(ax, 78 + len(shown) * 10.9, y, "|", 13.5, G, mono=True)
            y += 38
        for i, (lab, sub, c) in enumerate((
            ("Python", "pandas · scikit-learn", B),
            ("RFM", "Recency · Frequency · Monetary", G),
            ("K-Means", "k = 5 behaviour groups", Y),
        )):
            k = ease(sg(t, 0.55 + i * 0.12, 0.75 + i * 0.12))
            y = 160 + i * 140
            box(ax, 890 + 40 * (1 - k), y, 340, 120, a=k, ec=c)
            T(ax, 915 + 40 * (1 - k), y + 56, lab, 26, c, "bold", a=k)
            T(ax, 915 + 40 * (1 - k), y + 88, sub, 12, MUTE, a=k)
        return finish(fig, ax, t)

    if scene_id == 3:
        fig, ax = newfig()
        glow(ax, t * 4)
        heading(ax, "RFM scoring", "Each customer gets 1 to 5 on Recency, Frequency and Monetary (by quintile)", t)
        specs = [
            ("Recency", "days since last transaction", "recency_days", True, [0, 1, 3, 10, 30, 100, 300]),
            ("Frequency", "successful transactions", "frequency", False, [0, 3, 10, 30, 100, 300, 1000]),
            ("Monetary", "total spend over 24 months (Rs)", "monetary", False, [0, 1e3, 1e4, 1e5, 1e6]),
        ]
        for i, (nm, sub, col, inv, ticks) in enumerate(specs):
            x0 = 40 + i * 410
            box(ax, x0, 150, 390, 430)
            T(ax, x0 + 20, 188, nm, 20, INK, "bold")
            T(ax, x0 + 20, 212, sub, 11, MUTE)
            v = np.log1p(df[col].values)
            a = fig.add_axes([(x0 + 14) / W, 1 - 560 / H, 362 / W, 300 / H])
            style(a)
            hc, he = np.histogram(v, bins=32)
            h = hc * ease(sg(t, 0.06 + i * 0.06, 0.3 + i * 0.06))
            a.bar((he[:-1] + he[1:]) / 2, h, width=np.diff(he) * 0.9, color="#5b6684")
            a.set_ylim(0, hc.max() * 1.15)
            a.set_xlim(he[0], he[-1])
            a.set_yticks([])
            a.set_xticks(np.log1p(ticks))
            a.set_xticklabels([("%g" % x if x < 1000 else f"{int(x/1000)}K" if x < 1e6 else "1M") for x in ticks])
            q = np.concatenate([[he[0]], np.percentile(v, [20, 40, 60, 80]), [he[-1]]])
            for j in range(5):
                k = ease(sg(t, 0.38 + j * 0.08, 0.52 + j * 0.08))
                sc_ = 5 - j if inv else j + 1
                a.axvspan(q[j], q[j + 1], color=PAL[sc_ - 1], alpha=0.3 * k, lw=0)
                a.text((q[j] + q[j + 1]) / 2, hc.max() * 1.02, str(sc_), color=PAL[sc_ - 1], ha="center", fontsize=17, fontweight="bold", alpha=k)
        k = ease(sg(t, 0.86, 0.97))
        T(ax, 640, 640, "Score 5-5-5 = Champion      Score 1-1-1 = Lost / Dormant", 17, G, "bold", "center", a=k)
        return finish(fig, ax, t)

    if scene_id == 4:
        fig, ax = newfig()
        glow(ax, t * 3)
        heading(ax, "Eight RFM segments", f"Share of total transaction value (Rs {data['total_spend']/1e7:.1f} crore over 24 months)", t)
        max_ps = max(float(seg["ps"].max()), 1.0)
        for i, (nm, r) in enumerate(seg.iterrows()):
            y = 160 + i * 62
            k = ease(sg(t, 0.08 + i * 0.07, 0.45 + i * 0.07))
            c = SEGCOL.get(nm, B)
            T(ax, 50, y + 24, nm, 15, INK, a=k)
            T(ax, 50, y + 44, f"{r['pc']:.1f}% of customers", 11, MUTE, a=k)
            box(ax, 270, y + 8, 560, 30, fc="#1b2440", ec="none", r=14, a=k)
            box(ax, 270, y + 8, max(6, 560 * r["ps"] / max_ps * k), 30, fc=c, ec="none", r=14)
            T(ax, 850, y + 30, f"{r['ps'] * k:.1f}%", 16, INK, "bold", a=k)
        k = ease(sg(t, 0.55, 0.8))
        box(ax, 930, 160, 310, 340, a=k, ec=G)
        ch = seg.loc["Champions"]
        T(ax, 1085, 245, f"{ch['ps'] * ease(sg(t, 0.6, 0.95)):.1f}%", 46, G, "bold", "center", a=k)
        T(ax, 1085, 280, "of spend comes from", 13, MUTE, ha="center", a=k)
        T(ax, 1085, 362, f"{ch['pc']:.1f}%", 46, INK, "bold", "center", a=k)
        T(ax, 1085, 397, "of customers: Champions", 13, MUTE, ha="center", a=k)
        T(ax, 1085, 455, f"{df[df['rfm_segment']=='Champions']['monetary'].mean() / df['monetary'].mean():.1f}x average spend", 15, Y, "bold", "center", a=k)
        return finish(fig, ax, t)

    if scene_id == 5:
        dur = 16.0
        fig, ax = newfig()
        glow(ax, t * 3)
        heading(ax, "K-Means: watch the clusters form", "k = 5 on log-scaled, standardised R, F and M. Plotted: recency vs spend.", t)
        box(ax, 40, 130, 800, 560)
        sx = fig.add_axes([60 / W, 1 - 670 / H, 760 / W, 520 / H])
        style(sx)
        ts = t * dur
        n_steps = len(steps)
        px, py = X[:, 0], X[:, 2]
        unproj = lambda c: sc.inverse_transform(c)
        t_init, t_it = 2.4, 3.4
        per = (dur - 1.8 - t_it) / max(n_steps, 1)
        k_pts = ease(sg(ts, 0.2, 1.6))
        cols = np.tile(np.append(to_rgb("#6b7690"), 1.0), (n_total, 1))
        cols[:, 3] = 0.55 * k_pts
        cen = steps[0][0]
        lab_cur = None
        it_now = -1
        inert = []
        if ts >= t_init:
            u = (ts - t_it) / per
            it_now = int(np.clip(np.floor(u), -1, n_steps - 1)) if ts >= t_it else -1
            for j in range(max(it_now + 1, 0)):
                inert.append(steps[j][2])
            if it_now >= 0:
                c0, lab, _, c1 = steps[it_now]
                f = u - it_now
                fa, fm = ease(sg(f, 0, 0.45)), ease(sg(f, 0.5, 1))
                prev = steps[it_now - 1][1] if it_now > 0 else None
                newc = np.array([to_rgb(cen_col(l)) for l in lab])
                newc = np.c_[newc, np.full(n_total, 0.9)]
                oldc = cols if prev is None else np.c_[np.array([to_rgb(cen_col(l)) for l in prev]), np.full(n_total, 0.9)]
                cols = oldc + (newc - oldc) * fa
                cen = c0 + (c1 - c0) * fm
                lab_cur = lab
            if ts >= dur - 1.8:
                cen = steps[-1][3]
                cols = np.c_[np.array([to_rgb(cen_col(l)) for l in fin_labels]), np.full(n_total, 0.9)]
                lab_cur = fin_labels
        sx.scatter(px, py, s=7, c=cols, linewidths=0)
        sx.set_xlim(-0.2, np.log1p(360))
        sx.set_ylim(-0.3, np.log1p(7e6))
        sx.set_xticks(np.log1p([0, 1, 3, 10, 30, 100, 300]))
        sx.set_xticklabels(["0", "1", "3", "10", "30", "100", "300"])
        sx.set_yticks(np.log1p([0, 1e3, 1e4, 1e5, 1e6]))
        sx.set_yticklabels(["0", "1K", "10K", "100K", "1M"])
        sx.set_xlabel("Recency (days)", color=MUTE, fontsize=10)
        sx.set_ylabel("Total spend (Rs)", color=MUTE, fontsize=10)
        if ts >= 1.6:
            cu = unproj(cen)
            kc = ease(sg(ts, 1.6, 2.3))
            done = ts >= dur - 1.8
            for k in range(5):
                c = cen_col(k)
                sx.scatter(cu[k, 0], cu[k, 2], s=420 * kc, c=c, edgecolors="white", linewidths=2.5, zorder=5, alpha=kc)
                if done:
                    sx.annotate(CNAME[cmap[k]], (cu[k, 0], cu[k, 2]), xytext=(12, 14), textcoords="offset points", color=c, fontsize=12, fontweight="bold", zorder=6)
        box(ax, 870, 130, 370, 560)
        status = "Starting centres (k-means++)" if ts < t_it else ("Converged" if ts >= dur - 1.8 else f"Iteration {it_now + 1} of {n_steps}")
        if ts < t_init - 0.8:
            status = "Customers plotted as grey dots"
        T(ax, 890, 168, status, 13, G if ts >= dur - 1.8 else INK, "bold")
        T(ax, 890, 215, "Inertia (lower = tighter)", 12, MUTE)
        box(ax, 890, 228, 330, 130, fc="#0d1424", ec="none", r=10)
        if len(inert) > 1:
            v = np.array(inert)
            xs = 905 + np.arange(len(v)) / max(n_steps - 1, 1) * 300
            denom = max(steps[0][2] - steps[-1][2] * 0.97, 1e-6)
            ys = 345 - (v - steps[-1][2] * 0.97) / denom * 100
            ax.plot(xs, ys, color=Y, lw=2.5)
            ax.scatter(xs[-1], ys[-1], s=50, c=Y, zorder=5)
        if inert:
            T(ax, 1215, 255, fmt(inert[-1]), 14, Y, "bold", "right")
        T(ax, 890, 395, "Customers per cluster", 12, MUTE)
        for k in range(5):
            y = 420 + k * 50
            n_ = int((lab_cur == k).sum()) if lab_cur is not None else 0
            ax.add_patch(plt.Circle((900, y + 8), 7, fc=cen_col(k), ec="none", alpha=1 if lab_cur is not None else 0.3))
            nm = CNAME[cmap[k]] if ts >= dur - 1.8 else f"Cluster {k + 1}"
            T(ax, 918, y + 13, nm, 13, INK)
            T(ax, 1215, y + 13, fmt(n_), 13, INK, "bold", "right")
            box(ax, 918, y + 22, 300 * n_ / max(n_total, 1) * 1.6, 6, fc=cen_col(k), ec="none", r=3)
        return finish(fig, ax, t)

    if scene_id == 6:
        fig, ax = newfig()
        glow(ax, t * 4)
        heading(ax, "Five behaviour groups", "What K-Means found in the data", t)
        for i, c in enumerate([0, 1, 2, 3, 4]):
            x = 40 + i * 245
            k = ease(sg(t, 0.08 + i * 0.08, 0.3 + i * 0.08))
            y = 150 + 30 * (1 - k)
            col = CCOL[c]
            r = cl.loc[c]
            box(ax, x, y, 225, 300, a=k, ec=col, lw=2)
            T(ax, x + 18, y + 40, CNAME[c], 16, col, "bold", a=k)
            T(ax, x + 18, y + 95, fmt(r["n"] * ease(sg(t, 0.15 + i * 0.08, 0.6))), 30, INK, "bold", a=k)
            T(ax, x + 18, y + 118, "customers", 11, MUTE, a=k)
            rec = "no transactions" if c == 4 else f"{r['rec']:.1f} days"
            T(ax, x + 18, y + 165, rec, 14, INK, a=k)
            T(ax, x + 18, y + 185, "since last purchase", 10, MUTE, a=k)
            T(ax, x + 18, y + 220, f"{r['fr']:.0f} txns", 14, INK, a=k)
            sp = "under Rs 1K" if r["sp"] < 1000 else f"Rs {r['sp'] / 1000:,.0f}K"
            T(ax, x + 18, y + 255, sp, 16, col, "bold", a=k)
            T(ax, x + 18, y + 275, "average spend", 10, MUTE, a=k)
        k = ease(sg(t, 0.6, 0.85))
        ar = df[df["rfm_segment"] == "At Risk (High Value)"]
        gx, gy, gw, gh = 40, 490 + 20 * (1 - k), 1200, 160
        grad = np.linspace(0, 1, 256)[None, :, None] * (np.array(to_rgb(Y)) - np.array(to_rgb(R))) + np.array(to_rgb(R))
        patch = FancyBboxPatch((gx, gy), gw, gh, boxstyle="round,pad=0,rounding_size=22", fc="none", ec="none")
        ax.add_patch(patch)
        im = ax.imshow(grad, extent=(gx, gx + gw, gy + gh, gy), aspect="auto", alpha=k, zorder=3)
        im.set_clip_path(patch)
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)
        T(ax, 80, gy + 100, f"{len(ar) * ease(sg(t, 0.65, 0.9)):.0f}", 64, "#2a0d05", "bold", a=k)
        T(ax, 300, gy + 70, f"At Risk (High Value) customers hold Rs {ar['monetary'].sum() / 1e7:.1f} crore of history", 19, "#2a0d05", "bold", a=k)
        T(ax, 300, gy + 105, f"and have been silent for ~{ar['recency_days'].mean():.0f} days on average. Win them back first.", 17, "#2a0d05", "bold", a=k)
        return finish(fig, ax, t)

    if scene_id == 7:
        fig, ax = newfig()
        glow(ax, t * 4)
        heading(ax, "A playbook for every segment", "Match each group to the right offer", t)
        for i, (a_, b_, n_, d_, c) in enumerate(PB):
            x = 40 + (i % 3) * 405
            y = 150 + (i // 3) * 215
            k = ease(sg(t, 0.08 + i * 0.09, 0.3 + i * 0.09))
            s = 0.85 + 0.15 * k
            cx, cy = x + 190, y + 90
            box(ax, cx - 190 * s, cy - 90 * s, 380 * s, 180 * s, a=k, ec=c, lw=2)
            T(ax, x + 24, y + 48, a_, 20, c, "bold", a=k)
            T(ax, x + 24, y + 82, f"{b_}", 14, INK, "bold", a=k)
            T(ax, x + 24, y + 108, f"{n_:,} customers", 12, MUTE, a=k)
            T(ax, x + 24, y + 145, d_, 11.5, INK, a=k)
        k = ease(sg(t, 0.75, 0.92))
        T(ax, 640, 640, "Python  ·  RFM  ·  K-Means  ·  Customer RFM Dataset", 16, MUTE, ha="center", a=k)
        return finish(fig, ax, t)

    if scene_id == 8:
        fig, ax = newfig()
        glow(ax, t * 3)
        heading(ax, "Customers vs. spend", "Inner ring: share of customers.  Outer ring: share of spend.", t)
        cx, cy = 340, 420
        for col, r0, r1, p in (("pc", 115, 185, ease(sg(t, 0.08, 0.6))), ("ps", 200, 250, ease(sg(t, 0.2, 0.75)))):
            start = 270.0
            lim = 270 + 360 * p
            for i, (_, r) in enumerate(seg.iterrows()):
                ang = 360 * r[col] / 100
                a0, a1 = start, min(start + ang, lim)
                start += ang
                if a1 > a0:
                    ax.add_patch(Wedge((cx, cy), r1, a0, a1, width=r1 - r0, fc=DON[i % len(DON)], ec=BG, lw=2.5))
        k = ease(sg(t, 0.1, 0.5))
        T(ax, cx, cy + 8, fmt(n_total * k), 36, INK, "bold", "center")
        T(ax, cx, cy + 36, "customers", 13, MUTE, ha="center")
        T(ax, 700, 168, "Segment", 12, MUTE)
        T(ax, 1000, 168, "Customers", 12, MUTE, ha="right")
        T(ax, 1130, 168, "Spend", 12, MUTE, ha="right")
        T(ax, 1230, 168, "Ratio", 12, MUTE, ha="right")
        for i, (nm, r) in enumerate(seg.iterrows()):
            k = ease(sg(t, 0.15 + i * 0.07, 0.4 + i * 0.07))
            y = 205 + i * 58
            box(ax, 690 + 30 * (1 - k), y - 26, 550, 46, a=k * 0.8, r=12)
            ax.add_patch(plt.Circle((716 + 30 * (1 - k), y - 3), 8, fc=DON[i % len(DON)], ec="none", alpha=k))
            T(ax, 736 + 30 * (1 - k), y + 3, nm, 14, INK, a=k)
            T(ax, 1000, y + 3, f"{r['pc'] * k:.1f}%", 14, INK, "bold", "right", a=k)
            T(ax, 1130, y + 3, f"{r['ps'] * k:.1f}%", 14, DON[i % len(DON)], "bold", "right", a=k)
            ratio = r["ps"] / max(r["pc"], 1e-6)
            T(ax, 1228, y + 3, f"{ratio * k:.1f}x", 14, G if r["ps"] > r["pc"] else R, "bold", "right", a=k)
        return finish(fig, ax, t)

    if scene_id == 9:
        fig, ax = newfig()
        glow(ax, t * 3)
        heading(ax, "How concentrated is the spend?", "Customers sorted from biggest to smallest spender", t)
        box(ax, 40, 135, 780, 540)
        a = axpx(fig, 90, 160, 700, 470)
        p = ease(sg(t, 0.08, 0.75))
        idx = max(2, int(p * n_total))
        xx, cum = data["xx"], data["cum"]
        a.plot([0, 100], [0, 100], color=MUTE, lw=1.2, ls="--")
        a.fill_between(xx[:idx], cum[:idx], color=G, alpha=0.15)
        a.plot(xx[:idx], cum[:idx], color=G, lw=3.5)
        a.scatter(xx[idx - 1], cum[idx - 1], s=90, c=Y, zorder=5)
        a.set_xlim(0, 100)
        a.set_ylim(0, 102)
        a.set_xticks(range(0, 101, 20))
        a.set_xticklabels([f"{v}%" for v in range(0, 101, 20)])
        a.set_yticks(range(0, 101, 20))
        a.set_yticklabels([f"{v}%" for v in range(0, 101, 20)])
        a.set_xlabel("Share of customers (biggest spenders first)", color=MUTE, fontsize=10)
        a.set_ylabel("Share of total spend", color=MUTE, fontsize=10)
        a.grid(color=LINE, lw=0.6, alpha=0.6)
        a.text(52, 40, "equal spend", color=MUTE, fontsize=10, rotation=36)
        for j, pc in enumerate((10, 20, 50)):
            v = cum[int(pc / 100 * n_total) - 1]
            shown = p * 100 >= pc
            if shown:
                a.scatter(pc, v, s=70, c=[Y, B, P][j], zorder=6)
                a.vlines(pc, 0, v, colors=[Y, B, P][j], lw=1, ls=":")
            k = ease(sg(t, 0.2 + j * 0.2, 0.45 + j * 0.2)) if shown else 0
            y = 170 + j * 150
            box(ax, 860, y, 380, 130, a=k, ec=[Y, B, P][j], lw=2)
            T(ax, 885, y + 50, f"Top {pc}% of customers hold", 15, MUTE, a=k)
            T(ax, 885, y + 105, f"{v * k:.1f}%", 36, [Y, B, P][j], "bold", a=k)
            T(ax, 1110, y + 105, "of all spend", 13, INK, a=k)
        return finish(fig, ax, t)

    if scene_id == 10:
        fig, ax = newfig()
        glow(ax, t * 3)
        heading(ax, "Where customers sit on the R × F grid", "Number of customers for each Recency score and Frequency score", t)
        hm = data["hm"]
        x0, y0, cs = 190, 160, 96
        mx = max(float(hm.values.max()), 1.0)
        for i, rs in enumerate(hm.index):
            T(ax, x0 - 30, y0 + i * cs + cs / 2 + 7, str(rs), 18, MUTE, "bold", "center")
            for j, fs in enumerate(hm.columns):
                n_ = hm.loc[rs, fs]
                k = ease(sg(t, 0.08 + (i + j) * 0.05, 0.3 + (i + j) * 0.05))
                f = n_ / mx
                col = np.array(to_rgb("#1b2440")) * (1 - f) + np.array(to_rgb(G)) * f
                box(ax, x0 + j * cs + 3 + (1 - k) * 40, y0 + i * cs + 3 + (1 - k) * 40, (cs - 6) * k, (cs - 6) * k, fc=col, ec="none", r=10)
                if k > 0.6:
                    T(ax, x0 + j * cs + cs / 2, y0 + i * cs + cs / 2 + 7, fmt(n_ * k), 15, "#06231a" if f > 0.45 else INK, "bold", "center", a=k)
        for j in range(5):
            T(ax, x0 + j * cs + cs / 2, y0 + 5 * cs + 28, str(j + 1), 18, MUTE, "bold", "center")
        T(ax, x0 + 2.5 * cs, y0 + 5 * cs + 62, "Frequency score  →", 13, MUTE, ha="center")
        T(ax, 70, y0 + 2.5 * cs, "Recency\nscore", 13, MUTE, ha="center")
        r_, f_ = np.unravel_index(hm.values.argmax(), hm.shape)
        k = ease(sg(t, 0.65, 0.9))
        box(ax, 760, 190, 470, 260, a=k, ec=G, lw=2)
        T(ax, 790, 245, "Biggest group", 14, MUTE, a=k)
        T(ax, 790, 310, f"{fmt(hm.values.max() * k)}", 50, G, "bold", a=k)
        T(ax, 790, 345, f"customers: Recency {hm.index[r_]}, Frequency {hm.columns[f_]}", 14, INK, a=k)
        T(ax, 790, 385, f"{hm.values.max() / n_total * 100:.1f}% of the base", 18, Y, "bold", a=k)
        T(ax, 790, 425, "Top-left = recent and frequent", 12, MUTE, a=k)
        return finish(fig, ax, t)

    if scene_id == 11:
        fig, ax = newfig()
        glow(ax, t * 3)
        heading(ax, "Segment map", "Bubble size = number of customers", t)
        box(ax, 40, 135, 1200, 540)
        a = axpx(fig, 90, 160, 1100, 480)
        g = df.groupby("rfm_segment").agg(n=("customer_id", "count"), rec=("recency_days", "mean"), sp=("monetary", "mean"))
        for i, (nm, r) in enumerate(g.iterrows()):
            k = ease(sg(t, 0.08 + i * 0.08, 0.45 + i * 0.08))
            x = np.log1p(r["rec"])
            y = np.log1p(r["sp"]) - (1 - k) * 0.9
            a.scatter(x, y, s=r["n"] * 2.2 * k, c=SEGCOL.get(nm, B), alpha=0.75, edgecolors="white", linewidths=1.2 * k, zorder=4)
            if k > 0.5:
                a.annotate(nm, (x, y), xytext=(0, -20 - np.sqrt(r["n"] * 2.2) / 2), textcoords="offset points", ha="center", color=INK, fontsize=11, alpha=(k - 0.5) * 2)
        a.set_xlim(-0.3, np.log1p(330))
        a.set_ylim(np.log1p(3.5e4), np.log1p(1.5e6))
        a.set_xticks(np.log1p([0, 1, 3, 10, 30, 100, 300]))
        a.set_xticklabels(["0", "1", "3", "10", "30", "100", "300"])
        a.set_yticks(np.log1p([5e4, 1e5, 3e5, 1e6]))
        a.set_yticklabels(["50K", "100K", "300K", "1M"])
        a.grid(color=LINE, lw=0.6, alpha=0.6)
        a.set_xlabel("Average recency (days since last purchase)", color=MUTE, fontsize=10)
        a.set_ylabel("Average spend (Rs)", color=MUTE, fontsize=10)
        return finish(fig, ax, t)

    if scene_id == 12:
        fig, ax = newfig()
        glow(ax, t * 3)
        heading(ax, "How each group was acquired", "Acquisition channel mix inside every K-Means cluster", t)
        ch_tab = pd.crosstab(df["kmeans_cluster"], df["acquisition_channel"], normalize="index") * 100
        chs = list(ch_tab.columns)
        for j, c in enumerate(chs):
            k = ease(sg(t, 0.05 + j * 0.04, 0.2 + j * 0.04))
            x = 300 + j * 150
            ax.add_patch(plt.Circle((x, 168), 7, fc=CHC[j % len(CHC)], ec="none", alpha=k))
            T(ax, x + 14, 173, c, 12, INK, a=k)
        for i, cid in enumerate([0, 1, 2, 3, 4]):
            y = 215 + i * 85
            k0 = ease(sg(t, 0.1 + i * 0.09, 0.3 + i * 0.09))
            T(ax, 50, y + 24, CNAME[cid], 15, CCOL[cid], "bold", a=k0)
            T(ax, 50, y + 44, f"{int(cl.loc[cid, 'n']):,} customers", 11, MUTE, a=k0)
            x = 300
            grow = ease(sg(t, 0.15 + i * 0.09, 0.6 + i * 0.09))
            for j, c in enumerate(chs):
                pct = float(ch_tab.loc[cid, c]) if cid in ch_tab.index else 0.0
                w = 900 * pct / 100 * grow
                if w > 1:
                    box(ax, x, y + 4, w - 2, 52, fc=CHC[j % len(CHC)], ec="none", r=8)
                if w > 55:
                    T(ax, x + w / 2, y + 36, f"{pct:.0f}%", 12, "#06231a", "bold", "center")
                x += w
        k = ease(sg(t, 0.8, 0.95))
        T(ax, 640, 665, "Channel mix is broadly similar across clusters: behaviour, not acquisition, separates the groups.", 14, MUTE, ha="center", a=k)
        return finish(fig, ax, t)

    if scene_id == 13:
        fig, ax = newfig()
        glow(ax, t * 3)
        heading(ax, "Income drives spend", "Average 24-month spend by income band (Rs thousand)", t)
        ib, inc_mean, inc_share = data["ib"], data["inc_mean"], data["inc_share"]
        base, mxh, tops = 590, 360, []
        denom = max(float(inc_mean.max()), 1.0)
        for i, b in enumerate(ib):
            k = ease(sg(t, 0.08 + i * 0.1, 0.45 + i * 0.1))
            v = float(inc_mean[b])
            h = mxh * v / denom * k
            x = 120 + i * 200
            box(ax, x, base - h, 140, max(h, 2), fc=[B, B, "#6c7cff", P, G][i], ec="none", r=10)
            T(ax, x + 70, base - h - 14, f"{v / 1000 * k:.0f}K", 22, INK, "bold", "center", a=k)
            T(ax, x + 70, base + 30, "Under 3L" if b == "<3L" else b, 15, INK, "bold", "center")
            T(ax, x + 70, base + 52, f"{inc_share[b]:.0f}% of customers", 11, MUTE, ha="center")
            tops.append((x + 70, base - mxh * v / denom))
        p = sg(t, 0.55, 0.8)
        for i in range(4):
            a_, b_ = tops[i], tops[i + 1]
            q = np.clip(p * 4 - i, 0, 1)
            if q > 0:
                ax.plot([a_[0], a_[0] + (b_[0] - a_[0]) * q], [a_[1] - 52, a_[1] - 52 + (b_[1] - a_[1]) * q], color=Y, lw=3)
        k = ease(sg(t, 0.75, 0.95))
        box(ax, 160, 170, 330, 90, a=k, ec=Y, lw=2)
        ratio = float(inc_mean.max()) / max(float(inc_mean.min()), 1.0)
        T(ax, 185, 228, f"{ratio * k:.1f}x", 38, Y, "bold", a=k)
        T(ax, 300, 228, "top vs. bottom\nincome band", 13, INK, a=k)
        return finish(fig, ax, t)

    if scene_id == 14:
        fig, ax = newfig()
        glow(ax, t * 3)
        heading(ax, "Customer sign-ups over time", "New customers per month", t)
        box(ax, 40, 135, 1200, 540)
        a = axpx(fig, 90, 160, 1100, 470)
        sm = data["sm"]
        v = sm.values
        n_m = len(v)
        p = ease(sg(t, 0.06, 0.85))
        u = p * max(n_m - 1, 1)
        i0 = int(u)
        xs = list(range(min(i0 + 1, n_m)))
        ys = list(v[: i0 + 1])
        if i0 < n_m - 1:
            xs.append(u)
            ys.append(v[i0] + (v[i0 + 1] - v[i0]) * (u - i0))
        a.fill_between(xs, ys, color=B, alpha=0.2)
        a.plot(xs, ys, color=B, lw=3)
        if xs:
            a.scatter(xs[-1], ys[-1], s=90, c=Y, zorder=5)
        a.set_xlim(0, max(n_m - 1, 1))
        a.set_ylim(0, max(float(v.max()) * 1.15, 1.0))
        lab = [i for i, pd_ in enumerate(sm.index) if pd_.month == 1]
        a.set_xticks(lab)
        a.set_xticklabels([str(sm.index[i].year) for i in lab])
        a.grid(color=LINE, lw=0.6, alpha=0.6)
        a.set_ylabel("Sign-ups per month", color=MUTE, fontsize=10)
        k = ease(sg(t, 0.1, 0.3))
        cum_val = int(v[: i0 + 1].sum())
        box(ax, 960, 150, 250, 100, a=k, ec=G)
        T(ax, 980, 205, fmt(cum_val), 34, G, "bold", a=k)
        T(ax, 980, 235, "customers so far", 12, MUTE, a=k)
        pk = int(v.argmax())
        if i0 >= pk:
            a.scatter(pk, v[pk], s=80, c=Y, zorder=6)
            a.text(pk - 1, v[pk] + 5, f"Peak: {v[pk]} in {sm.index[pk].strftime('%b %Y')}", color=Y, fontsize=12, fontweight="bold", ha="right")
        return finish(fig, ax, t)

    raise ValueError(f"Unknown scene_id: {scene_id}")


SCENE_NAMES = {
    1: "1 · Case Study Overview",
    2: "2 · Built in Python",
    3: "3 · RFM Scoring",
    4: "4 · Eight RFM Segments",
    5: "5 · K-Means Convergence",
    6: "6 · Five Behaviour Groups",
    7: "7 · Segment Playbook",
    8: "8 · Customers vs. Spend (Donut)",
    9: "9 · Spend Concentration (Lorenz)",
    10: "10 · R × F Heatmap Grid",
    11: "11 · Segment Bubble Map",
    12: "12 · Acquisition Channel Mix",
    13: "13 · Income vs. Spend",
    14: "14 · Sign-Ups Over Time",
}


def main():
    st.title("Customer Segmentation Analytics — RFM & K-Means")
    st.caption("Interactive Streamlit dashboard for RFM segmentation, K-Means clustering, and visual scene inspection.")

    with st.sidebar:
        st.header("Data & Controls")
        uploaded = st.file_uploader("Upload CSV (optional)", type=["csv"])
        source = uploaded if uploaded is not None else "customer_rfm_features.csv"

    try:
        data = load_and_analyze(source)
    except Exception as exc:
        st.error(f"Could not load dataset: {exc}")
        st.stop()

    df = data["df"]
    seg = data["seg"]
    cl = data["cl"]

    with st.sidebar:
        selected_scene = st.selectbox(
            "Visual Scene",
            options=list(SCENE_NAMES.keys()),
            format_func=lambda k: SCENE_NAMES[k],
            index=0,
        )
        progress_t = st.slider("Animation Timeline (t)", min_value=0.0, max_value=1.0, value=0.9, step=0.05)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Customers Profiled", f"{data['n_total']:,}")
    m2.metric("Total Spend (24M)", f"₹{data['total_spend']/1e7:.2f} Cr")
    m3.metric("K-Means Iterations", f"{len(data['steps'])}")
    ch_ps = seg.loc["Champions", "ps"] if "Champions" in seg.index else 0.0
    m4.metric("Champions Spend Share", f"{ch_ps:.1f}%")

    tab_scene, tab_rfm, tab_km, tab_data = st.tabs(
        ["Scene Viewer", "RFM Segments", "K-Means Clusters", "Data Explorer"]
    )

    with tab_scene:
        fig = render_scene(selected_scene, progress_t, data)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with tab_rfm:
        st.subheader("RFM Segment Breakdown")
        st.dataframe(
            seg.rename(columns={"n": "Customers", "pc": "Customer %", "sp": "Total Spend (₹)", "ps": "Spend %"}).style.format(
                {"Customers": "{:,.0f}", "Customer %": "{:.2f}%", "Total Spend (₹)": "₹{:,.0f}", "Spend %": "{:.2f}%"}
            ),
            use_container_width=True,
        )
        st.subheader("Action Playbook")
        for action, grp, cnt, offer, _ in PB:
            st.markdown(f"**{action}** — *{grp}* ({cnt:,} customers): {offer}")

    with tab_km:
        st.subheader("K-Means Cluster Summary")
        cl_disp = cl.copy()
        cl_disp.index = [f"{idx} · {CNAME[idx]}" if idx < len(CNAME) else str(idx) for idx in cl_disp.index]
        st.dataframe(
            cl_disp.rename(columns={"n": "Customers", "rec": "Avg Recency (days)", "fr": "Avg Frequency", "sp": "Avg Spend (₹)"}).style.format(
                {"Customers": "{:,.0f}", "Avg Recency (days)": "{:.1f}", "Avg Frequency": "{:.1f}", "Avg Spend (₹)": "₹{:,.0f}"}
            ),
            use_container_width=True,
        )

    with tab_data:
        st.subheader("Customer Features Preview")
        st.dataframe(df.head(50), use_container_width=True)
        csv_bytes = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Processed CSV",
            data=csv_bytes,
            file_name="customer_rfm_features.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()

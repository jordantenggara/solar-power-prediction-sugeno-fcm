import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# 1. Konfigurasi Halaman & Gaya Visual (UI/UX Pro Max: Dark Telemetry System)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Prediksi Daya Panel Surya — Fuzzy Sugeno & FCM",
    layout="wide",
    initial_sidebar_state="expanded",
)

PALETTE = {
    "bg": "#0F172A",
    "card": "#1B2336",
    "card_alt": "#242E44",
    "border": "#334155",
    "text": "#F8FAFC",
    "muted": "#94A3B8",
    "low": "#38BDF8",      # Sky
    "med": "#F59E0B",      # Amber
    "high": "#22C55E",     # Emerald
    "night": "#64748B",    # Slate
    "warn": "#F97316",     # Orange
}

CLUSTER_COLORS = [PALETTE["low"], PALETTE["med"], PALETTE["high"]]
CLUSTER_SYMBOLS = ["circle", "square", "diamond"]

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fira+Code:wght@400;500;600;700&family=Fira+Sans:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Fira Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp {
    background-color: #0F172A;
    color: #F8FAFC;
}

section[data-testid="stSidebar"] {
    background-color: #131C31;
    border-right: 1px solid #334155;
}

.mono {
    font-family: 'Fira Code', monospace;
}

.hero-header {
    display: flex;
    align-items: center;
    gap: 14px;
    padding: 14px 18px;
    background: linear-gradient(135deg, rgba(27,35,54,0.95), rgba(30,41,59,0.75));
    border: 1px solid #334155;
    border-radius: 12px;
    margin-bottom: 18px;
}

.hero-title {
    margin: 0;
    font-size: 1.38rem;
    font-weight: 700;
    color: #F8FAFC;
    letter-spacing: -0.01em;
}

.hero-sub {
    margin: 2px 0 0 0;
    font-size: 0.88rem;
    color: #94A3B8;
}

.kpi-card {
    background: rgba(27, 35, 54, 0.88);
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 16px 18px;
    min-height: 132px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    transition: border-color 0.2s ease;
}

.kpi-card:hover {
    border-color: #475569;
}

.kpi-label {
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #94A3B8;
}

.kpi-value {
    font-family: 'Fira Code', monospace;
    font-size: 1.65rem;
    font-weight: 700;
    color: #F8FAFC;
    margin: 6px 0 4px 0;
    line-height: 1.15;
}

.kpi-sub {
    font-size: 0.82rem;
    color: #94A3B8;
}

.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 0.85rem;
    font-weight: 600;
    border: 1px solid transparent;
    width: fit-content;
    margin: 6px 0 4px 0;
}

.cap-track {
    width: 100%;
    height: 8px;
    background: #272F42;
    border-radius: 999px;
    overflow: hidden;
    margin-top: 8px;
}

.cap-fill {
    height: 100%;
    border-radius: 999px;
    transition: width 0.25s ease;
}

.section-head {
    display: flex;
    align-items: center;
    gap: 10px;
    margin: 22px 0 10px 0;
    padding-bottom: 6px;
    border-bottom: 1px solid #272F42;
}

.section-tag {
    font-family: 'Fira Code', monospace;
    font-size: 0.72rem;
    font-weight: 600;
    color: #22C55E;
    background: rgba(34, 197, 94, 0.12);
    border: 1px solid rgba(34, 197, 94, 0.35);
    padding: 2px 8px;
    border-radius: 6px;
}

.section-title {
    margin: 0;
    font-size: 1.08rem;
    font-weight: 600;
    color: #F8FAFC;
}

.warn-inline {
    background: rgba(249, 115, 22, 0.12);
    border-left: 3px solid #F97316;
    color: #FDBA74;
    padding: 6px 10px;
    border-radius: 0 6px 6px 0;
    font-size: 0.78rem;
    margin: -6px 0 10px 0;
}

.night-banner {
    background: rgba(100, 116, 139, 0.16);
    border: 1px solid #475569;
    border-left: 4px solid #94A3B8;
    border-radius: 8px;
    padding: 12px 16px;
    color: #E2E8F0;
    font-size: 0.9rem;
    margin-bottom: 14px;
}
</style>
"""

SOLAR_SVG = """
<svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="#22C55E" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
  <circle cx="12" cy="12" r="4"></circle>
  <path d="M12 2v2"></path><path d="M12 20v2"></path>
  <path d="m4.93 4.93 1.41 1.41"></path><path d="m17.66 17.66 1.41 1.41"></path>
  <path d="M2 12h2"></path><path d="M20 12h2"></path>
  <path d="m6.34 17.66-1.41 1.41"></path><path d="m19.07 4.93-1.41 1.41"></path>
</svg>
"""


# ---------------------------------------------------------------------------
# 2. Pemuatan Model & Fungsi Inti (FCM + Sugeno Orde-1)
# ---------------------------------------------------------------------------
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sugeno_fcm_plant1.npz")


@st.cache_data
def load_model(path: str) -> dict:
    data = np.load(path, allow_pickle=True)
    return {
        "centers_fcm": data["centers_fcm"].astype(float),
        "sigmas_fcm": data["sigmas_fcm"].astype(float),
        "centers_hybrid": data["centers_hybrid"].astype(float),
        "sigmas_hybrid": data["sigmas_hybrid"].astype(float),
        "theta_hybrid": data["theta_hybrid"].astype(float),
        "x_min": data["x_min"].astype(float),
        "x_max": data["x_max"].astype(float),
        "y_scale": float(data["y_scale"][0]),
        "features": [str(f) for f in data["features"]],
        "labels": [str(l) for l in data["cluster_labels"]],
    }


def fcm_membership(x_norm: np.ndarray, centers: np.ndarray, m: float = 2.0) -> np.ndarray:
    """Derajat keanggotaan FCM u_k(x) berdasarkan jarak Euclidean (Bezdek, 1981)."""
    dists = np.linalg.norm(x_norm[None, :] - centers, axis=1)
    dists_safe = np.maximum(dists, 1e-10)
    exp = 2.0 / (m - 1.0)
    ratio = (dists_safe[:, None] / dists_safe[None, :]) ** exp
    return 1.0 / ratio.sum(axis=1)


def run_inference(model: dict, irr: float, t_mod: float, t_amb: float) -> dict:
    """Jalankan clustering FCM + inferensi fuzzy Sugeno orde-1 untuk 1 input."""
    x_raw = np.array([irr, t_mod, t_amb], dtype=float)
    x_norm = (x_raw - model["x_min"]) / (model["x_max"] - model["x_min"])

    # Keanggotaan FCM (menggunakan pusat cluster awal hasil FCM)
    u_fcm = fcm_membership(x_norm, model["centers_fcm"], m=2.0)

    # Derajat keanggotaan Gaussian (Hybrid Learning)
    diff = (x_norm[None, :] - model["centers_hybrid"]) / model["sigmas_hybrid"]
    mu = np.exp(-0.5 * (diff ** 2))                    # (C, D)
    w = np.prod(mu, axis=1)                            # (C,)
    w_sum = max(float(w.sum()), 1e-12)
    w_bar = w / w_sum

    # Konsekuen linear tiap aturan (dikonversi ke satuan kW)
    x_aug = np.append(x_norm, 1.0)
    f_kw = (model["theta_hybrid"] @ x_aug) * model["y_scale"]
    contrib_kw = w_bar * f_kw

    is_night = irr <= 0.0
    if is_night:
        y_kw = 0.0
        ratio = 0.0
        category = "Tidak Aktif / Malam"
        tier_color = PALETTE["night"]
        decision_note = "Tidak ada radiasi surya. Inverter dalam mode siaga (standby)."
    else:
        y_kw = float(np.clip(np.sum(contrib_kw), 0.0, None))
        ratio = y_kw / model["y_scale"]
        if ratio < 0.25:
            category = "Rendah"
            tier_color = PALETTE["low"]
            decision_note = "Pembangkitan rendah (pagi/sore/berawan). Prioritaskan pasokan cadangan jaringan."
        elif ratio < 0.65:
            category = "Sedang"
            tier_color = PALETTE["med"]
            decision_note = "Pembangkitan stabil menengah. Operasi normal untuk suplai beban dasar."
        else:
            category = "Tinggi"
            tier_color = PALETTE["high"]
            decision_note = "Pembangkitan optimal mendekati puncak. Siap suplai beban puncak / ekspor jaringan."

    return {
        "x_raw": x_raw,
        "x_norm": x_norm,
        "u_fcm": u_fcm,
        "mu": mu,
        "w": w,
        "w_bar": w_bar,
        "f_kw": f_kw,
        "contrib_kw": contrib_kw,
        "y_kw": y_kw,
        "ratio": ratio,
        "is_night": is_night,
        "category": category,
        "tier_color": tier_color,
        "decision_note": decision_note,
        "dom_fcm_idx": int(np.argmax(u_fcm)),
        "dom_rule_idx": int(np.argmax(w_bar)),
    }


# ---------------------------------------------------------------------------
# 3. Helper Grafik Plotly (Konsisten dengan Dark Telemetry Theme)
# ---------------------------------------------------------------------------
def base_plotly_layout(height: int = 300, margin: dict | None = None) -> dict:
    return dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.55)",
        font=dict(family="Fira Sans, sans-serif", color=PALETTE["text"], size=12),
        height=height,
        margin=margin or dict(l=46, r=20, t=38, b=42),
    )


def plot_fcm_bars(labels: list[str], u_fcm: np.ndarray) -> go.Figure:
    fig = go.Figure(
        go.Bar(
            x=u_fcm * 100.0,
            y=[f"C{i+1}: {lbl}" for i, lbl in enumerate(labels)],
            orientation="h",
            marker=dict(color=CLUSTER_COLORS, line=dict(color="#0F172A", width=1)),
            text=[f"{v * 100:.1f}% (u={v:.3f})" for v in u_fcm],
            textposition="outside",
            textfont=dict(family="Fira Code, monospace", size=11, color=PALETTE["text"]),
            hovertemplate="%{y}<br>Keanggotaan FCM: %{x:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(**base_plotly_layout(height=225, margin=dict(l=92, r=90, t=32, b=34)))
    fig.update_layout(title=dict(text="Derajat Keanggotaan FCM Input (uₖ)", font=dict(size=13)))
    fig.update_xaxes(range=[0, 118], title="Keanggotaan (%)", gridcolor="#272F42", zeroline=False)
    fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
    return fig


def plot_fcm_map(model: dict, res: dict) -> go.Figure:
    x_min, x_max = model["x_min"], model["x_max"]
    c_phys = model["centers_fcm"] * (x_max - x_min) + x_min
    s_phys = model["sigmas_fcm"] * (x_max - x_min)

    fig = go.Figure()
    theta = np.linspace(0, 2 * np.pi, 100)
    for k, lbl in enumerate(model["labels"]):
        # Elips sebaran ±1 sigma FCM
        ex = np.clip(c_phys[k, 0] + s_phys[k, 0] * np.cos(theta), 0.0, 1.3)
        ey = c_phys[k, 1] + s_phys[k, 1] * np.sin(theta)
        fig.add_trace(
            go.Scatter(
                x=ex, y=ey, mode="lines",
                line=dict(color=CLUSTER_COLORS[k], width=1.4, dash="dot"),
                fill="toself",
                fillcolor=f"rgba({int(CLUSTER_COLORS[k][1:3],16)}, {int(CLUSTER_COLORS[k][3:5],16)}, {int(CLUSTER_COLORS[k][5:7],16)}, 0.10)",
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[c_phys[k, 0]], y=[c_phys[k, 1]],
                mode="markers+text",
                name=f"Pusat C{k+1} ({lbl})",
                text=[f"C{k+1}: {lbl}"],
                textposition="top center",
                textfont=dict(size=11, color=CLUSTER_COLORS[k]),
                marker=dict(
                    symbol="x", size=13, color=CLUSTER_COLORS[k],
                    line=dict(color="#F8FAFC", width=1.2),
                ),
                hovertemplate=(
                    f"<b>Pusat Cluster {k+1} ({lbl})</b><br>"
                    f"Iradiasi: {c_phys[k,0]:.3f}<br>"
                    f"Suhu Modul: {c_phys[k,1]:.2f} °C<br>"
                    f"Suhu Lingkungan: {c_phys[k,2]:.2f} °C<extra></extra>"
                ),
            )
        )

    # Titik input pengguna saat ini
    fig.add_trace(
        go.Scatter(
            x=[res["x_raw"][0]], y=[res["x_raw"][1]],
            mode="markers",
            name="Input Anda",
            marker=dict(
                symbol="star", size=16, color="#F8FAFC",
                line=dict(color=res["tier_color"], width=2),
            ),
            hovertemplate=(
                "<b>Input Anda</b><br>"
                f"Iradiasi: {res['x_raw'][0]:.3f}<br>"
                f"Suhu Modul: {res['x_raw'][1]:.2f} °C<extra></extra>"
            ),
        )
    )

    fig.update_layout(**base_plotly_layout(height=340, margin=dict(l=52, r=18, t=38, b=46)))
    fig.update_layout(
        title=dict(text="Posisi Input terhadap Pusat & Sebaran (±1σ) Cluster FCM", font=dict(size=13)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=10)),
    )
    fig.update_xaxes(title="Iradiasi", range=[-0.04, max(1.28, res["x_raw"][0] + 0.08)], gridcolor="#272F42")
    fig.update_yaxes(title="Suhu Modul (°C)", range=[14, max(69, res["x_raw"][1] + 5)], gridcolor="#272F42")
    return fig


def plot_membership_chart(model: dict, res: dict, feat_idx: int, show_fcm: bool) -> go.Figure:
    feat_names_id = ["Iradiasi", "Suhu Modul (°C)", "Suhu Lingkungan (°C)"]
    x_lo, x_hi = model["x_min"][feat_idx], model["x_max"][feat_idx]
    val = res["x_raw"][feat_idx]
    val_norm = res["x_norm"][feat_idx]

    grid_min = min(0.0, val_norm - 0.08)
    grid_max = max(1.0, val_norm + 0.08)
    x_grid = np.linspace(grid_min, grid_max, 240)
    x_phys = x_grid * (x_hi - x_lo) + x_lo

    fig = go.Figure()
    for k, lbl in enumerate(model["labels"]):
        if show_fcm:
            mu_fcm = np.exp(-0.5 * ((x_grid - model["centers_fcm"][k, feat_idx]) / model["sigmas_fcm"][k, feat_idx]) ** 2)
            fig.add_trace(
                go.Scatter(
                    x=x_phys, y=mu_fcm, mode="lines",
                    name=f"{lbl} (FCM)",
                    line=dict(color=CLUSTER_COLORS[k], width=1.4, dash="dash"),
                    opacity=0.45,
                    hovertemplate=f"{lbl} (FCM)<br>x=%{{x:.3f}}<br>μ=%{{y:.3f}}<extra></extra>",
                )
            )

        mu_hyb = np.exp(-0.5 * ((x_grid - model["centers_hybrid"][k, feat_idx]) / model["sigmas_hybrid"][k, feat_idx]) ** 2)
        fig.add_trace(
            go.Scatter(
                x=x_phys, y=mu_hyb, mode="lines",
                name=f"{lbl} (Hybrid)",
                line=dict(color=CLUSTER_COLORS[k], width=2.4),
                hovertemplate=f"{lbl} (Hybrid)<br>x=%{{x:.3f}}<br>μ=%{{y:.3f}}<extra></extra>",
            )
        )

        # Titik potong input pengguna pada kurva Hybrid
        fig.add_trace(
            go.Scatter(
                x=[val], y=[res["mu"][k, feat_idx]],
                mode="markers",
                showlegend=False,
                marker=dict(
                    symbol=CLUSTER_SYMBOLS[k], size=9, color=CLUSTER_COLORS[k],
                    line=dict(color="#F8FAFC", width=1.5),
                ),
                hovertemplate=f"<b>{lbl}</b><br>Input={val:.3f}<br>μ={res['mu'][k, feat_idx]:.4f}<extra></extra>",
            )
        )

    fig.add_vline(
        x=val, line_width=1.6, line_dash="dot", line_color="#F8FAFC",
        annotation_text=f"x={val:.2f}",
        annotation_position="top right",
        annotation_font=dict(family="Fira Code, monospace", size=10, color="#F8FAFC"),
    )

    fig.update_layout(**base_plotly_layout(height=280, margin=dict(l=42, r=14, t=54, b=42)))
    fig.update_layout(
        title=dict(text=feat_names_id[feat_idx], font=dict(size=13)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(size=9.5)),
    )
    fig.update_xaxes(title=feat_names_id[feat_idx], gridcolor="#272F42")
    fig.update_yaxes(title="μ(x)" if feat_idx == 0 else "", range=[-0.04, 1.09], gridcolor="#272F42")
    return fig


def plot_rule_contributions(labels: list[str], res: dict) -> go.Figure:
    y_vals = [0.0] * len(labels) if res["is_night"] else res["contrib_kw"]
    weights = [0.0] * len(labels) if res["is_night"] else res["w_bar"]
    fig = go.Figure(
        go.Bar(
            x=[f"R{i+1}: {lbl}" for i, lbl in enumerate(labels)],
            y=y_vals,
            marker=dict(color=CLUSTER_COLORS, line=dict(color="#0F172A", width=1)),
            text=[f"{v:,.0f} kW<br>(w̄={w:.2f})" for v, w in zip(y_vals, weights)],
            textposition="outside",
            textfont=dict(family="Fira Code, monospace", size=11, color=PALETTE["text"]),
            hovertemplate="%{x}<br>Kontribusi: %{y:,.2f} kW<extra></extra>",
        )
    )
    ymax = max(max(y_vals) * 1.28, 1000.0)
    fig.update_layout(**base_plotly_layout(height=275, margin=dict(l=54, r=18, t=38, b=38)))
    fig.update_layout(title=dict(text="Kontribusi Terbobot per Aturan Sugeno (w̄_k · f_k)", font=dict(size=13)))
    fig.update_yaxes(title="Kontribusi (kW)", range=[0, ymax], gridcolor="#272F42")
    fig.update_xaxes(gridcolor="rgba(0,0,0,0)")
    return fig


# ---------------------------------------------------------------------------
# 4. Aplikasi Utama Streamlit
# ---------------------------------------------------------------------------
def main():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    if not os.path.exists(MODEL_PATH):
        st.error(
            f"File model `{MODEL_PATH}` tidak ditemukan. "
            "Jalankan notebook `solar_fuzzy_sugeno_fcm.ipynb` terlebih dahulu untuk menghasilkan `sugeno_fcm_plant1.npz`."
        )
        return

    model = load_model(MODEL_PATH)
    x_min, x_max = model["x_min"], model["x_max"]

    # Preset skenario realistis Plant 1 (mewakili 4 kategori daya)
    presets = {
        "Malam": (0.00, 22.0, 23.0),
        "Pagi Berawan": (0.20, 29.0, 24.5),
        "Siang Normal": (0.48, 41.0, 28.0),
        "Puncak Cerah": (0.98, 56.0, 32.5),
    }

    if "irr" not in st.session_state:
        st.session_state.irr, st.session_state.t_mod, st.session_state.t_amb = presets["Siang Normal"]

    # --- SIDEBAR: 1. INPUT PENGGUNA ---
    with st.sidebar:
        st.markdown("### 1. Input Kondisi Cuaca")
        st.caption("Atur parameter sensor cuaca Plant 1 atau pilih skenario cepat di bawah.")

        p_cols = st.columns(2)
        for idx, (pname, vals) in enumerate(presets.items()):
            if p_cols[idx % 2].button(pname, width="stretch"):
                st.session_state.irr, st.session_state.t_mod, st.session_state.t_amb = vals

        st.divider()

        irr = st.slider(
            "Iradiasi Matahari (IRRADIATION)",
            min_value=0.00, max_value=1.25, step=0.01, key="irr",
            help=f"Rentang data latih siang Plant 1: {x_min[0]:.3f} – {x_max[0]:.3f}",
        )
        if irr > x_max[0]:
            st.markdown(
                f'<div class="warn-inline">Iradiasi ({irr:.2f}) melebihi batas latih ({x_max[0]:.2f}) — mode ekstrapolasi.</div>',
                unsafe_allow_html=True,
            )

        t_mod = st.slider(
            "Suhu Modul Panel (°C)",
            min_value=15.0, max_value=70.0, step=0.5, key="t_mod",
            help=f"Rentang data latih Plant 1: {x_min[1]:.1f} – {x_max[1]:.1f} °C",
        )
        if t_mod < x_min[1] or t_mod > x_max[1]:
            st.markdown(
                f'<div class="warn-inline">Suhu modul ({t_mod:.1f} °C) di luar rentang latih [{x_min[1]:.1f}, {x_max[1]:.1f}] °C.</div>',
                unsafe_allow_html=True,
            )

        t_amb = st.slider(
            "Suhu Lingkungan (°C)",
            min_value=18.0, max_value=40.0, step=0.5, key="t_amb",
            help=f"Rentang data latih Plant 1: {x_min[2]:.1f} – {x_max[2]:.1f} °C",
        )
        if t_amb < x_min[2] or t_amb > x_max[2]:
            st.markdown(
                f'<div class="warn-inline">Suhu lingkungan ({t_amb:.1f} °C) di luar rentang latih [{x_min[2]:.1f}, {x_max[2]:.1f}] °C.</div>',
                unsafe_allow_html=True,
            )

        st.divider()
        show_fcm_overlay = st.toggle(
            "Tampilkan kurva awal FCM (putus-putus)",
            value=True,
            help="Membandingkan fungsi keanggotaan awal hasil FCM terhadap hasil optimasi Hybrid Learning.",
        )

        st.divider()
        st.caption(
            "**Info Model Terlatih**\n\n"
            "- Dataset: Plant 1 (4135001), 22 Inverter\n"
            "- Clustering: FCM ($C=3, m=2$)\n"
            "- Estimasi: Hybrid (Ridge-LSE + GD)\n"
            "- Test Siang (7 hari): $R^2=0.9925$, RMSE `658.5 kW`"
        )

    # Jalankan inferensi
    res = run_inference(model, irr, t_mod, t_amb)

    # --- HEADER ---
    st.markdown(
        f"""
        <div class="hero-header">
            <div>{SOLAR_SVG}</div>
            <div>
                <h1 class="hero-title">Prediksi Daya Keluaran Panel Surya (AC Power)</h1>
                <p class="hero-sub">
                    Sistem Fuzzy Takagi–Sugeno Orde-1 &middot; Fuzzy C-Means (C=3) &middot; Estimasi Parameter Hybrid Learning (Plant 1)
                </p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if res["is_night"]:
        st.markdown(
            '<div class="night-banner">'
            '<strong>Aturan Fisik Malam Hari Aktif:</strong> Karena <code>IRRADIATION = 0.00</code>, '
            'sistem menetapkan daya keluaran secara deterministik ke <strong>0.00 kW</strong> (44,4% observasi Plant 1 adalah malam hari tanpa pembangkitan). '
            'Grafik clustering dan fungsi keanggotaan di bawah tetap ditampilkan sebagai referensi posisi suhu saat ini.'
            '</div>',
            unsafe_allow_html=True,
        )

    # --- 5. KEPUTUSAN AKHIR (HERO KPI ROW) ---
    k1, k2, k3, k4 = st.columns(4)

    with k1:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Prediksi Daya AC</div>
                <div class="kpi-value">{res['y_kw']:,.2f} <span style="font-size:0.95rem;color:#94A3B8;">kW</span></div>
                <div class="kpi-sub mono">{res['y_kw'] / 1000.0:.2f} MW (total 22 inverter)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    pct = min(res["ratio"] * 100.0, 100.0)
    with k2:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Utilisasi Kapasitas Puncak</div>
                <div class="kpi-value">{res['ratio'] * 100.0:.1f}%</div>
                <div class="kpi-sub">Dari puncak latih {model['y_scale']:,.0f} kW</div>
                <div class="cap-track"><div class="cap-fill" style="width:{pct:.1f}%;background:{res['tier_color']};"></div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    r_hex = int(res["tier_color"][1:3], 16)
    g_hex = int(res["tier_color"][3:5], 16)
    b_hex = int(res["tier_color"][5:7], 16)
    with k3:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Keputusan Akhir / Kategori</div>
                <div class="status-pill" style="color:{res['tier_color']};background:rgba({r_hex},{g_hex},{b_hex},0.14);border-color:rgba({r_hex},{g_hex},{b_hex},0.4);">
                    <span style="width:8px;height:8px;border-radius:50%;background:{res['tier_color']};display:inline-block;"></span>
                    {res['category']}
                </div>
                <div class="kpi-sub">{res['decision_note']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    dom_label = "Aturan Malam" if res["is_night"] else f"R{res['dom_rule_idx']+1} — {model['labels'][res['dom_rule_idx']]}"
    dom_sub = (
        "Deterministik (IRR = 0)"
        if res["is_night"]
        else f"Bobot penyalaan w̄ = {res['w_bar'][res['dom_rule_idx']]:.4f} | FCM: C{res['dom_fcm_idx']+1} ({model['labels'][res['dom_fcm_idx']]})"
    )
    with k4:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Aturan / Cluster Dominan</div>
                <div class="kpi-value" style="font-size:1.35rem;">{dom_label}</div>
                <div class="kpi-sub mono">{dom_sub}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # --- SECTION A: 2. HASIL CLUSTERING FUZZY (FCM) ---
    st.markdown(
        '<div class="section-head"><span class="section-tag">01 / CLUSTERING</span>'
        '<h2 class="section-title">Hasil Clustering Fuzzy C-Means (FCM)</h2></div>',
        unsafe_allow_html=True,
    )
    c_left, c_right = st.columns([1.05, 1.25], gap="large")
    with c_left:
        st.plotly_chart(plot_fcm_bars(model["labels"], res["u_fcm"]), width="stretch")
        centers_phys = model["centers_fcm"] * (x_max - x_min) + x_min
        fcm_df = pd.DataFrame(
            {
                "Cluster": [f"C{k+1} ({lbl})" for k, lbl in enumerate(model["labels"])],
                "Iradiasi": np.round(centers_phys[:, 0], 3),
                "Suhu Modul (°C)": np.round(centers_phys[:, 1], 2),
                "Suhu Lingk. (°C)": np.round(centers_phys[:, 2], 2),
                "Keanggotaan u_k": np.round(res["u_fcm"], 4),
            }
        )
        st.dataframe(fcm_df, width="stretch", hide_index=True)

    with c_right:
        st.plotly_chart(plot_fcm_map(model, res), width="stretch")

    # --- SECTION B: 3. FUNGSI KEANGGOTAAN GAUSSIAN ---
    st.markdown(
        '<div class="section-head"><span class="section-tag">02 / MEMBERSHIP</span>'
        '<h2 class="section-title">Fungsi Keanggotaan Gaussian (Inisialisasi FCM vs. Hybrid Learning)</h2></div>',
        unsafe_allow_html=True,
    )
    mf_cols = st.columns(3)
    for j in range(3):
        with mf_cols[j]:
            st.plotly_chart(
                plot_membership_chart(model, res, feat_idx=j, show_fcm=show_fcm_overlay),
                width="stretch",
            )

    # --- SECTION C: 4. HASIL INFERENSI FUZZY SUGENO ---
    st.markdown(
        '<div class="section-head"><span class="section-tag">03 / INFERENSI</span>'
        '<h2 class="section-title">Hasil Inferensi Fuzzy Sugeno Orde-1 & Defuzzifikasi</h2></div>',
        unsafe_allow_html=True,
    )
    inf_left, inf_right = st.columns([1.35, 1.0], gap="large")
    with inf_left:
        rule_df = pd.DataFrame(
            {
                "Aturan": [f"R{k+1} ({lbl})" for k, lbl in enumerate(model["labels"])],
                "μ_IRR": np.round(res["mu"][:, 0], 4),
                "μ_Tmod": np.round(res["mu"][:, 1], 4),
                "μ_Tamb": np.round(res["mu"][:, 2], 4),
                "w_k": np.round(res["w"], 4),
                "w̄_k": np.round(res["w_bar"], 4),
                "f_k (kW)": np.round(res["f_kw"], 2),
                "w̄_k · f_k (kW)": np.round(res["contrib_kw"], 2),
            }
        )
        st.dataframe(rule_df, width="stretch", hide_index=True)

        if res["is_night"]:
            st.latex(r"\hat{y} = 0.00\text{ kW} \quad (\text{karena } \text{IRRADIATION} \le 0)")
        else:
            terms = " + ".join(
                f"({res['w_bar'][k]:.4f} \\times {res['f_kw'][k]:,.1f})"
                for k in range(len(model["labels"]))
            )
            st.latex(rf"\hat{{y}} = \sum_{{k=1}}^{{3}} \bar{{w}}_k f_k(x) = {terms} = {res['y_kw']:,.2f}\text{{ kW}}")

    with inf_right:
        st.plotly_chart(plot_rule_contributions(model["labels"], res), width="stretch")

    # --- DETAIL BASIS ATURAN & PARAMETER (EXPANDABLE) ---
    with st.expander("Lihat Basis Aturan IF–THEN Sugeno & Parameter Hasil Estimasi Hybrid Learning"):
        c_hyb_phys = model["centers_hybrid"] * (x_max - x_min) + x_min
        s_hyb_phys = model["sigmas_hybrid"] * (x_max - x_min)
        theta_kw = model["theta_hybrid"] * model["y_scale"]
        for k, lbl in enumerate(model["labels"]):
            st.markdown(
                f"**R{k+1} ({lbl})**: `IF` Iradiasi ≈ `{c_hyb_phys[k,0]:.3f}` (σ=`{s_hyb_phys[k,0]:.3f}`) "
                f"`AND` Suhu Modul ≈ `{c_hyb_phys[k,1]:.1f}°C` `AND` Suhu Lingkungan ≈ `{c_hyb_phys[k,2]:.1f}°C`  \n"
                f"`THEN` $f_{k+1}(x) = {theta_kw[k,0]:.1f}\\tilde{{x}}_1 + ({theta_kw[k,1]:.1f})\\tilde{{x}}_2 "
                f"+ ({theta_kw[k,2]:.1f})\\tilde{{x}}_3 + ({theta_kw[k,3]:.1f})$ kW"
            )


if __name__ == "__main__":
    main()

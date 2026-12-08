import base64
import io
import os
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

from db import (
    init_db,
    get_conn,
    get_next_pin_number,
    update_pin_position,
    convert_pdf_or_image,
    seed_sample_project,
    attach_missing_sample_photos,
    normalize_and_copy_photo,
    rotate_photo,
    delete_pin,
    delete_photo,
    delete_drawing,
    UPLOAD_DIR,
)
from ai_engine import analyze_construction_photo, CompletionEstimator

APP_TITLE = "Interaktivní stavební výkres"

st.set_page_config(page_title=APP_TITLE, layout="wide", page_icon="🏗️")

_comp_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "canvas_component")
_canvas_comp = components.declare_component("zoomable_drawing_canvas", path=_comp_dir)

init_db()
if "ml_estimator" not in st.session_state:
    st.session_state.ml_estimator = CompletionEstimator()

with st.spinner("Inicializuji datovou základnu a AI modely..."):
    seed_sample_project(analyze_construction_photo)

STATUS_COLORS = {
    "OK": "#16a34a",
    "výhrada": "#eab308",
    "kolize": "#dc2626",
    "vyžaduje upřesnění": "#2563eb",
}

PROFESE_COLORS = {
    "Hrubá stavba": "#64748b",
    "Střešní kce": "#b45309",
    "Elektro": "#eab308",
    "ZTI": "#0284c7",
    "VZT": "#06b6d4",
    "Izolace": "#9333ea",
    "Výtahy": "#dc2626",
    "Omítky": "#d97706",
    "Obklady": "#ec4899",
    "Podlahy": "#16a34a",
    "Fasáda a okna": "#2563eb",
    "Jiné": "#6b7280",
}

PROFESE_OPTIONS = list(PROFESE_COLORS.keys())


@st.cache_data(show_spinner=False)
def get_image_base64_and_size(image_path: str) -> tuple[str, int, int]:
    with Image.open(image_path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        buf = io.BytesIO()
        rgb.save(buf, format="PNG", optimize=True)
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return b64, w, h


def resolve_media_path(raw_path: str | None) -> str | None:
    if not raw_path:
        return None
    normalized = str(raw_path).replace("\\", "/")
    candidates = [
        str(raw_path),
        normalized,
        os.path.join(UPLOAD_DIR, os.path.basename(normalized)),
        os.path.join("sample_data", os.path.basename(normalized)),
    ]
    for cand in candidates:
        if cand and os.path.isfile(cand):
            return cand

    base_name = os.path.basename(normalized).lower()
    for folder in (UPLOAD_DIR, "sample_data"):
        if os.path.isdir(folder):
            for fn in os.listdir(folder):
                full = os.path.join(folder, fn)
                if os.path.isfile(full) and fn.lower() == base_name:
                    return full
    return None


# --- SIDEBAR ---
st.sidebar.title(f"🏗️ {APP_TITLE}")

with st.sidebar.expander("➕ Nahrát nový výkres (PDF / Obrázek / DWG)", expanded=False):
    new_name = st.text_input("Název výkresu", placeholder="Např. Půdorys 2.NP")
    uploaded_drawing = st.file_uploader("Výkres (PDF, PNG, JPG)", type=["pdf", "png", "jpg", "jpeg"])
    uploaded_dwg = st.file_uploader("Volitelná DWG příloha (.dwg)", type=["dwg"])

    if st.button("Uložit výkres", use_container_width=True):
        if uploaded_drawing and new_name.strip():
            img_path, w, h = convert_pdf_or_image(uploaded_drawing.read(), uploaded_drawing.name)
            dwg_path = None
            if uploaded_dwg:
                dwg_path = os.path.join(UPLOAD_DIR, uploaded_dwg.name)
                with open(dwg_path, "wb") as f:
                    f.write(uploaded_dwg.read())

            conn = get_conn()
            conn.execute(
                "INSERT INTO drawings (name, image_path, dwg_path, width, height) VALUES (?, ?, ?, ?, ?)",
                (new_name.strip(), img_path, dwg_path, w, h),
            )
            conn.commit()
            conn.close()
            st.success("Výkres nahrán!")
            st.rerun()
        else:
            st.error("Zadej název a vyber soubor výkresu.")

conn = get_conn()
drawings = conn.execute("SELECT * FROM drawings ORDER BY id DESC").fetchall()

if not drawings:
    st.warning("Zatím není nahrán žádný výkres. Nahraj jej v levém panelu.")
    st.stop()

drawing_map = {f"#{d['id']} – {d['name']}": d for d in drawings}
selected_drawing_label = st.sidebar.selectbox("Aktivní výkres", list(drawing_map.keys()))
active_drawing = drawing_map[selected_drawing_label]

with st.sidebar.expander("🗑️ Smazat aktivní výkres", expanded=False):
    st.warning(f"Smaže se výkres **{active_drawing['name']}** včetně všech jeho bodů a fotek.")
    confirm_d_del = st.checkbox(
        "Potvrzuji smazání výkresu",
        key=f"conf_del_drawing_{active_drawing['id']}",
    )
    if st.button(
        "🗑️ Trvale smazat výkres",
        type="primary",
        disabled=not confirm_d_del,
        key=f"btn_del_drawing_{active_drawing['id']}",
    ):
        delete_drawing(active_drawing["id"])
        st.success("Výkres byl smazán.")
        st.rerun()

if active_drawing["dwg_path"] and os.path.exists(active_drawing["dwg_path"]):
    with open(active_drawing["dwg_path"], "rb") as f:
        st.sidebar.download_button(
            "📐 Stáhnout zdrojové DWG",
            data=f,
            file_name=os.path.basename(active_drawing["dwg_path"]),
            use_container_width=True,
        )

if st.sidebar.button("📸 Načíst fotky ze sample_data", use_container_width=True):
    with st.spinner("Připojuji a analyzuji fotky ze sample_data..."):
        attach_missing_sample_photos(analyze_construction_photo, force=True)
    st.rerun()

st.sidebar.divider()
st.sidebar.subheader("🔎 Filtry bodů")
filter_prof = st.sidebar.multiselect("Profese", PROFESE_OPTIONS, default=[])
filter_status = st.sidebar.multiselect("Stav (Fáze 1)", list(STATUS_COLORS.keys()), default=[])
search_text = st.sidebar.text_input("Hledat v názvu / místnosti", placeholder="např. VÝT. nebo 1.1.5")

all_pins = conn.execute(
    "SELECT * FROM pins WHERE drawing_id = ? ORDER BY pin_number ASC, id ASC",
    (active_drawing["id"],),
).fetchall()

pins = []
for p in all_pins:
    if filter_prof and p["profese"] not in filter_prof:
        continue
    if filter_status and p["status"] not in filter_status:
        continue
    if search_text.strip():
        q = search_text.strip().lower()
        hay = f"{p['pin_number']} {p['title']} {p['work_report'] or ''} {p['sub_comment'] or ''}".lower()
        if q not in hay:
            continue
    pins.append(p)

if all_pins:
    df_export = pd.DataFrame([dict(r) for r in all_pins])
    csv_bytes = df_export.to_csv(index=False).encode("utf-8-sig")
    st.sidebar.download_button(
        "📥 Exportovat body (CSV)",
        data=csv_bytes,
        file_name=f"body_vykres_{active_drawing['id']}.csv",
        mime="text/csv",
        use_container_width=True,
    )

# --- HLAVNÍ OBRAZOVKA ---
st.title(f"📐 {APP_TITLE}")
st.caption(f"Aktivní podklad: {active_drawing['name']}")

top_c1, top_c2, top_c3, top_c4 = st.columns([1.25, 1.2, 1.1, 1.0])
with top_c1:
    color_mode = st.radio(
        "🎨 Barvy bodů podle",
        ["Podle stavu", "Podle profese"],
        horizontal=True,
    )
with top_c2:
    allow_add_pin = st.toggle("➕ Nové body dvojklikem", value=True)
    move_pins_mode = st.toggle("🖐️ Posouvat body tažením", value=False)
with top_c3:
    full_width_canvas = st.toggle("🖥️ Široký režim výkresu", value=False)
with top_c4:
    canvas_height = st.select_slider("Výška plátna", options=[520, 640, 780, 920], value=640)

if color_mode == "Podle stavu":
    legend_items = " &nbsp;|&nbsp; ".join(
        [f"<span style='color:{col};font-weight:bold;'>●</span> `{st_name}`" for st_name, col in STATUS_COLORS.items()]
    )
    st.markdown(f"**Legenda stavů:** &nbsp; {legend_items}", unsafe_allow_html=True)
else:
    legend_items = " &nbsp;|&nbsp; ".join(
        [f"<span style='color:{col};font-size:15px;'>●</span> `{pr_name}`" for pr_name, col in PROFESE_COLORS.items()]
    )
    st.markdown(f"**Legenda profesí / subdodávek:** &nbsp; {legend_items}", unsafe_allow_html=True)


def get_pin_color(pin_row) -> str:
    if color_mode == "Podle profese":
        return PROFESE_COLORS.get(pin_row["profese"], "#6b7280")
    return STATUS_COLORS.get(pin_row["status"], "#ef4444")


selected_pin_id = None
if pins:
    pin_labels = [
        f"Bod #{p['pin_number']} | {p['title']} [{p['profese']} | {p['status'].upper()}]" for p in pins
    ]
    if full_width_canvas:
        sel_idx = st.selectbox("Vybraný kontrolní prvek", range(len(pins)), format_func=lambda i: pin_labels[i])
        selected_pin_id = pins[sel_idx]["id"]
    else:
        sel_idx = 0

pins_for_js = [
    {
        "id": p["id"],
        "pin_number": p["pin_number"],
        "x_rel": p["x_rel"],
        "y_rel": p["y_rel"],
        "color": get_pin_color(p),
    }
    for p in pins
]

img_path = resolve_media_path(active_drawing["image_path"])
if not img_path:
    pdf_fallback = None
    if os.path.isdir("sample_data"):
        for fn in os.listdir("sample_data"):
            if fn.lower().endswith(".pdf"):
                pdf_fallback = os.path.join("sample_data", fn)
                break

    if pdf_fallback and os.path.exists(pdf_fallback):
        with open(pdf_fallback, "rb") as f:
            rebuilt_path, rw, rh = convert_pdf_or_image(f.read(), os.path.basename(pdf_fallback))
        conn.execute(
            "UPDATE drawings SET image_path = ?, width = ?, height = ? WHERE id = ?",
            (rebuilt_path, rw, rh, active_drawing["id"]),
        )
        conn.commit()
        img_path = rebuilt_path
    else:
        st.warning("Obrázek výkresu nebyl na disku nalezen. Nahraj výkres znovu v levém panelu.")
        st.stop()

b64, img_w, img_h = get_image_base64_and_size(img_path)


def show_canvas():
    val = _canvas_comp(
        img_b64=b64,
        img_w=img_w,
        img_h=img_h,
        pins=pins_for_js,
        selected_id=selected_pin_id,
        allow_add=allow_add_pin,
        move_pins_mode=move_pins_mode,
        height_px=canvas_height,
        key=f"canvas_comp_{active_drawing['id']}_{color_mode}",
    )
    if isinstance(val, dict):
        nonce = val.get("nonce")
        if st.session_state.get("last_canvas_nonce") != nonce:
            st.session_state["last_canvas_nonce"] = nonce
            action = val.get("action", "add")
            if action == "move" and "pin_id" in val:
                update_pin_position(val["pin_id"], val["x_rel"], val["y_rel"])
                st.rerun()
            elif action == "add" and "x_rel" in val and "y_rel" in val:
                st.session_state["new_pin_rel"] = (float(val["x_rel"]), float(val["y_rel"]))
                st.session_state["suggested_pin_num"] = get_next_pin_number(active_drawing["id"])
                st.rerun()


if full_width_canvas:
    show_canvas()
    col_map, col_panel = st.columns([0.01, 1.0])
else:

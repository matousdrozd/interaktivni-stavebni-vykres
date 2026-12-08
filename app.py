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
    col_map, col_panel = st.columns([1.35, 1.0], gap="large")
    with col_map:
        show_canvas()

with col_panel:
    # --- FORMULÁŘ PRO NOVÝ BOD PO DVOJKLIKU ---
    if "new_pin_rel" in st.session_state:
        nx, ny = st.session_state["new_pin_rel"]
        default_num = int(st.session_state.get("suggested_pin_num", get_next_pin_number(active_drawing["id"])))
        with st.container(border=True):
            st.subheader(f"📍 Nový kontrolní bod ({nx*100:.2f} %, {ny*100:.2f} %)")
            with st.form("create_pin_form"):
                p_num = st.number_input("Číslo bodu", min_value=1, max_value=999, value=default_num, step=1)
                p_title = st.text_input("Název prvku / místnosti", placeholder="Např. Rozvaděč R1 – chodba 1.0.1")
                p_prof = st.selectbox("Profese / subdodávka", PROFESE_OPTIONS)
                p_status = st.selectbox("Status (Fáze 1)", list(STATUS_COLORS.keys()))
                p_comment = st.text_area("Komentář subdodavatele", height=70)
                c1, c2 = st.columns(2)
                submitted = c1.form_submit_button("✅ Založit bod", use_container_width=True)
                cancelled = c2.form_submit_button("❌ Zrušit", use_container_width=True)

                if submitted and p_title.strip():
                    conn.execute(
                        """
                        INSERT INTO pins (
                            drawing_id, pin_number, x_rel, y_rel, title, profese, status, sub_comment
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (active_drawing["id"], int(p_num), nx, ny, p_title.strip(), p_prof, p_status, p_comment),
                    )
                    conn.commit()
                    del st.session_state["new_pin_rel"]
                    st.rerun()
                elif cancelled:
                    del st.session_state["new_pin_rel"]
                    st.rerun()

    # --- DETAIL EXISTUJÍCÍHO BODU ---
    if not pins:
        st.info("Žádný bod neodpovídá filtrům, nebo udělej dvojklik do výkresu a přidej nový kontrolní bod.")
    else:
        pin_labels = [
            f"Bod #{p['pin_number']} | {p['title']} [{p['profese']} | {p['status'].upper()}]" for p in pins
        ]
        if not full_width_canvas:
            sel_idx = st.selectbox("Vybraný kontrolní prvek", range(len(pins)), format_func=lambda i: pin_labels[i])
        pin = pins[sel_idx]

        pin_photos = conn.execute(
            "SELECT * FROM photos WHERE pin_id = ? ORDER BY id DESC", (pin["id"],)
        ).fetchall()
        photo_count = len(pin_photos)

        visual_pct = 55
        first_ph_path = resolve_media_path(pin_photos[0]["orig_path"]) if photo_count > 0 else None
        if first_ph_path:
            cv_info = analyze_construction_photo(
                first_ph_path,
                profese=pin["profese"] or "",
                title=pin["title"] or "",
                work_report=pin["work_report"] or "",
            )
            visual_pct = int(cv_info.get("visual_pct", 55))

        ml_pct = st.session_state.ml_estimator.estimate_completion(
            pin["profese"],
            pin["status"],
            pin["progress_pct"],
            pin["modification_req"] or "",
            photo_count,
            visual_pct=visual_pct,
        )

        st.info(
            f"🤖 **AI / ML Odhad zhotovení prvku:** **{ml_pct} %** "
            f"(hlášeno v kartě: {pin['progress_pct'] or 0} % | fotek: {photo_count})"
        )

        with st.expander("🗑️ Smazat tento kontrolní bod", expanded=False):
            st.warning(f"Chystáš se trvale smazat **Bod #{pin['pin_number']} – {pin['title']}**.")
            confirm_del = st.checkbox("Potvrzuji, že chci tento bod smazat", key=f"conf_del_{pin['id']}")
            if st.button("🗑️ Trvale smazat bod", type="primary", disabled=not confirm_del, key=f"btn_del_{pin['id']}"):
                delete_pin(pin["id"])
                st.success("Kontrolní bod byl smazán.")
                st.rerun()

        tab1, tab2, tab3 = st.tabs([
            "1️⃣ Fáze 1: Subdodávky",
            "2️⃣ Fáze 2: Provádění",
            "📸 Fotodokumentace & AI rozbor",
        ])

        with tab1:
            with st.form(f"phase1_{pin['id']}"):
                f1_num = st.number_input("Číslo bodu", min_value=1, max_value=999, value=int(pin["pin_number"]), step=1)
                f1_title = st.text_input("Název prvku / bodu", value=pin["title"])
                f1_prof = st.selectbox(
                    "Profese / subdodávka",
                    PROFESE_OPTIONS,
                    index=PROFESE_OPTIONS.index(pin["profese"]) if pin["profese"] in PROFESE_OPTIONS else 0,
                )
                f1_status = st.selectbox(
                    "Status vyjádření",
                    list(STATUS_COLORS.keys()),
                    index=list(STATUS_COLORS.keys()).index(pin["status"]),
                )
                f1_comment = st.text_area("Komentář subdodavatele", value=pin["sub_comment"] or "", height=80)
                f1_deadline = st.text_input("Navržený termín", value=pin["proposed_deadline"] or "2026-12-22")
                f1_mod = st.text_area("Požadavek na úpravu projektu / stavby", value=pin["modification_req"] or "", height=70)

                if st.form_submit_button("💾 Uložit Fázi 1", use_container_width=True):
                    conn.execute(
                        """
                        UPDATE pins
                        SET pin_number=?, title=?, profese=?, status=?, sub_comment=?, proposed_deadline=?, modification_req=?
                        WHERE id=?
                        """,
                        (int(f1_num), f1_title.strip(), f1_prof, f1_status, f1_comment, f1_deadline, f1_mod, pin["id"]),
                    )
                    conn.commit()
                    st.success("Fáze 1 aktualizována.")
                    st.rerun()

        with tab2:
            with st.form(f"phase2_{pin['id']}"):
                f2_pct = st.slider("Manuálně hlášené procento dokončení (%)", 0, 100, int(pin["progress_pct"] or 0))
                f2_report = st.text_area("Popis provedených prací", value=pin["work_report"] or "", height=90)
                f2_extra = st.text_area("Další doplňující informace / poznámky ze stavby", value=pin["extra_notes"] or "", height=80)

                if st.form_submit_button("💾 Uložit Fázi 2", use_container_width=True):
                    conn.execute(
                        """
                        UPDATE pins SET progress_pct=?, work_report=?, extra_notes=?
                        WHERE id=?
                        """,
                        (f2_pct, f2_report, f2_extra, pin["id"]),
                    )
                    conn.commit()
                    st.success("Průběh provádění uložen.")
                    st.rerun()

        with tab3:
            new_photo = st.file_uploader(
                "Nahrát fotografii ze stavby (automaticky spustí AI rozbor)",
                type=["jpg", "jpeg", "png"],
                key=f"up_{pin['id']}",
            )
            if new_photo and st.button("🚀 Nahrát a analyzovat", key=f"btn_up_{pin['id']}", use_container_width=True):
                raw_tmp = os.path.join(UPLOAD_DIR, f"tmp_{pin['id']}_{new_photo.name}")
                save_path = os.path.join(UPLOAD_DIR, f"pin{pin['id']}_{new_photo.name}")
                with open(raw_tmp, "wb") as f:
                    f.write(new_photo.read())
                normalize_and_copy_photo(raw_tmp, save_path)
                if os.path.exists(raw_tmp) and raw_tmp != save_path:
                    try:
                        os.remove(raw_tmp)
                    except OSError:
                        pass

                with st.spinner("Probíhá AI rozbor fotografie..."):
                    cv_out = analyze_construction_photo(
                        save_path,
                        profese=pin["profese"] or "",
                        title=pin["title"] or "",
                        work_report=pin["work_report"] or "",
                    )
                conn.execute(
                    """
                    INSERT INTO photos (pin_id, orig_path, annotated_path, cv_summary)
                    VALUES (?, ?, ?, ?)
                    """,
                    (pin["id"], save_path, None, cv_out["summary"]),
                )
                conn.commit()
                st.success("Fotografie analyzována a uložena.")
                st.rerun()

            if not pin_photos:
                st.caption("Zatím u tohoto bodu není žádná fotografie.")

            for idx, ph in enumerate(pin_photos):
                ph_path = resolve_media_path(ph["orig_path"])
                st.markdown(f"**AI rozbor snímku:** {ph['cv_summary']}")
                if ph_path:
                    st.image(ph_path, caption="Fotografie ze stavby", use_container_width=True)

                b_rot_l, b_rot_r, b_del = st.columns([1, 1, 1.4])
                if b_rot_l.button("↺ Otočit -90°", key=f"rot_l_{pin['id']}_{ph['id']}_{idx}", use_container_width=True):
                    rotate_photo(ph["id"], -90)
                    upd_path = resolve_media_path(ph["orig_path"])
                    if upd_path:
                        cv_upd = analyze_construction_photo(
                            upd_path,
                            profese=pin["profese"] or "",
                            title=pin["title"] or "",
                            work_report=pin["work_report"] or "",
                        )
                        conn.execute("UPDATE photos SET cv_summary = ? WHERE id = ?", (cv_upd["summary"], ph["id"]))
                        conn.commit()
                    st.rerun()

                if b_rot_r.button("↻ Otočit +90°", key=f"rot_r_{pin['id']}_{ph['id']}_{idx}", use_container_width=True):
                    rotate_photo(ph["id"], 90)
                    upd_path = resolve_media_path(ph["orig_path"])
                    if upd_path:
                        cv_upd = analyze_construction_photo(
                            upd_path,
                            profese=pin["profese"] or "",
                            title=pin["title"] or "",
                            work_report=pin["work_report"] or "",
                        )
                        conn.execute("UPDATE photos SET cv_summary = ? WHERE id = ?", (cv_upd["summary"], ph["id"]))
                        conn.commit()
                    st.rerun()

                if b_del.button("🗑️ Smazat", key=f"del_ph_{pin['id']}_{ph['id']}_{idx}", use_container_width=True):
                    delete_photo(ph["id"])
                    st.rerun()
                st.divider()

conn.close()

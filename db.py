import os
import shutil
import sqlite3
import fitz  # PyMuPDF
from PIL import Image, ImageOps

DB_PATH = "stavba.db"
UPLOAD_DIR = "uploads"


def get_conn():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    conn = get_conn()
    cur = conn.cursor()

    cur.execute("""
    CREATE TABLE IF NOT EXISTS drawings (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        image_path TEXT NOT NULL,
        dwg_path TEXT,
        width INTEGER,
        height INTEGER
    )
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS pins (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        drawing_id INTEGER NOT NULL,
        pin_number INTEGER NOT NULL,
        x_rel REAL NOT NULL,
        y_rel REAL NOT NULL,
        title TEXT NOT NULL,
        profese TEXT NOT NULL,
        status TEXT NOT NULL,
        sub_comment TEXT,
        proposed_deadline TEXT,
        modification_req TEXT,
        progress_pct INTEGER DEFAULT 0,
        work_report TEXT,
        extra_notes TEXT,
        FOREIGN KEY (drawing_id) REFERENCES drawings(id)
    )
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS photos (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        pin_id INTEGER NOT NULL,
        orig_path TEXT NOT NULL,
        annotated_path TEXT,
        cv_summary TEXT,
        uploaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (pin_id) REFERENCES pins(id)
    )
    """)
    conn.commit()
    conn.close()


def get_next_pin_number(drawing_id: int) -> int:
    conn = get_conn()
    row = conn.execute(
        "SELECT COALESCE(MAX(pin_number), 0) + 1 AS next_num FROM pins WHERE drawing_id = ?",
        (drawing_id,),
    ).fetchone()
    conn.close()
    return int(row["next_num"]) if row else 1


def update_pin_position(pin_id: int, x_rel: float, y_rel: float):
    conn = get_conn()
    conn.execute(
        "UPDATE pins SET x_rel = ?, y_rel = ? WHERE id = ?",
        (round(float(x_rel), 4), round(float(y_rel), 4), int(pin_id)),
    )
    conn.commit()
    conn.close()


def convert_pdf_or_image(file_bytes: bytes, filename: str) -> tuple[str, int, int]:
    """Převede PDF (1. stranu ve 200 DPI) nebo obrázek na PNG."""
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    base, ext = os.path.splitext(filename)
    out_png = os.path.join(UPLOAD_DIR, f"{base}.png")

    if ext.lower() == ".pdf":
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        page = doc[0]
        pix = page.get_pixmap(dpi=200)
        pix.save(out_png)
    else:
        raw_path = os.path.join(UPLOAD_DIR, filename)
        with open(raw_path, "wb") as f:
            f.write(file_bytes)
        with Image.open(raw_path) as im:
            img = ImageOps.exif_transpose(im).convert("RGB")
            img.save(out_png, "PNG")

    with Image.open(out_png) as im:
        w, h = im.size
    return out_png, w, h


def normalize_and_copy_photo(src_path: str, dst_path: str):
    """Zkopíruje fotografii a srovná její orientaci podle EXIF dat."""
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    try:
        with Image.open(src_path) as im:
            transposed = ImageOps.exif_transpose(im)
            ext = os.path.splitext(dst_path)[1].lower()
            if ext in (".jpg", ".jpeg"):
                transposed.convert("RGB").save(dst_path, format="JPEG", quality=92)
            else:
                transposed.save(dst_path)
    except Exception:
        shutil.copy(src_path, dst_path)


def rotate_photo(photo_id: int, angle_cw: int):
    """Otočí uloženou fotografii o zadaný úhel ve směru hodinových ručiček (např. 90 nebo -90)."""
    conn = get_conn()
    row = conn.execute("SELECT orig_path FROM photos WHERE id = ?", (int(photo_id),)).fetchone()
    conn.close()
    if not row or not row["orig_path"] or not os.path.exists(row["orig_path"]):
        return

    p = row["orig_path"]
    with Image.open(p) as im:
        im = ImageOps.exif_transpose(im)
        rotated = im.rotate(-int(angle_cw), expand=True)
        ext = os.path.splitext(p)[1].lower()
        if ext in (".jpg", ".jpeg"):
            rotated.convert("RGB").save(p, format="JPEG", quality=92)
        else:
            rotated.save(p)


def delete_photo(photo_id: int):
    """Bezpečně smaže konkrétní fotografii z databáze i ze souborového systému."""
    conn = get_conn()
    row = conn.execute("SELECT id, orig_path, annotated_path FROM photos WHERE id = ?", (int(photo_id),)).fetchone()
    if not row:
        conn.close()
        return

    orig_path = row["orig_path"]
    ann_path = row["annotated_path"]

    conn.execute("DELETE FROM photos WHERE id = ?", (int(photo_id),))
    if orig_path:
        conn.execute("DELETE FROM photos WHERE orig_path = ?", (orig_path,))
    conn.commit()
    conn.close()

    conn = get_conn()
    for p in (orig_path, ann_path):
        if p and os.path.exists(p):
            still_used = conn.execute(
                "SELECT COUNT(*) AS c FROM photos WHERE orig_path = ? OR annotated_path = ?",
                (p, p),
            ).fetchone()["c"]
            if still_used == 0:
                try:
                    os.remove(p)
                except OSError:
                    pass
    conn.close()


def delete_pin(pin_id: int):
    conn = get_conn()
    photos = conn.execute("SELECT id FROM photos WHERE pin_id = ?", (int(pin_id),)).fetchall()
    conn.close()

    for ph in photos:
        delete_photo(ph["id"])

    conn = get_conn()
    conn.execute("DELETE FROM pins WHERE id = ?", (int(pin_id),))
    conn.commit()
    conn.close()


def delete_drawing(drawing_id: int):
    """Bezpečně smaže výkres včetně jeho kontrolních bodů, fotek a souvisejících souborů."""
    conn = get_conn()
    d_row = conn.execute(
        "SELECT id, image_path, dwg_path FROM drawings WHERE id = ?",
        (int(drawing_id),),
    ).fetchone()
    if not d_row:
        conn.close()
        return

    pins_rows = conn.execute(
        "SELECT id FROM pins WHERE drawing_id = ?",
        (int(drawing_id),),
    ).fetchall()
    conn.close()

    for p in pins_rows:
        delete_pin(p["id"])

    conn = get_conn()
    conn.execute("DELETE FROM drawings WHERE id = ?", (int(drawing_id),))
    conn.commit()
    conn.close()

    for path in (d_row["image_path"], d_row["dwg_path"]):
        if path and os.path.exists(path):
            try:
                os.remove(path)
            except OSError:
                pass


def _find_sample_images() -> list[str]:
    if not os.path.isdir("sample_data"):
        return []
    valid_exts = {".jpg", ".jpeg", ".png"}
    files = []
    for fn in sorted(os.listdir("sample_data")):
        if os.path.splitext(fn)[1].lower() in valid_exts:
            files.append(os.path.join("sample_data", fn))
    return files


def _match_photo_for_pin(keyword: str, available_files: list[str], used_files: set[str]) -> str | None:
    for path in available_files:
        if path in used_files:
            continue
        if keyword.lower() in os.path.basename(path).lower():
            used_files.add(path)
            return path
    for path in available_files:
        if path not in used_files:
            used_files.add(path)
            return path
    return None


def attach_missing_sample_photos(cv_analyzer_fn, force: bool = False):
    """
    Připojí vzorové fotky ze sample_data k bodům, které zatím žádné fotky nemají.
    Při force=False nepřipisuje fotky, pokud už nějaké fotky v databázi existují.
    """
    sample_imgs = _find_sample_images()
    if not sample_imgs:
        return

    conn = get_conn()
    cur = conn.cursor()

    if not force:
        existing_any = cur.execute("SELECT COUNT(*) AS c FROM photos").fetchone()["c"]
        if existing_any > 0:
            conn.close()
            return

    pins = cur.execute(
        "SELECT id, pin_number, title, profese, work_report FROM pins ORDER BY pin_number ASC, id ASC"
    ).fetchall()
    used = set()

    keywords = {1: "0394", 2: "0413", 3: "ba9a42f8", 4: "1084"}
    for p in pins:
        cnt = cur.execute("SELECT COUNT(*) AS c FROM photos WHERE pin_id = ?", (p["id"],)).fetchone()["c"]
        if cnt > 0:
            continue
        kw = keywords.get(p["pin_number"], "")
        matched = _match_photo_for_pin(kw, sample_imgs, used) if kw else _match_photo_for_pin("", sample_imgs, used)
        if matched and os.path.exists(matched):
            dst_photo = os.path.join(UPLOAD_DIR, f"pin{p['id']}_{os.path.basename(matched)}")
            normalize_and_copy_photo(matched, dst_photo)
            cv_res = cv_analyzer_fn(
                dst_photo,
                profese=p["profese"] or "",
                title=p["title"] or "",
                work_report=p["work_report"] or "",
            )
            cur.execute("""
                INSERT INTO photos (pin_id, orig_path, annotated_path, cv_summary)
                VALUES (?, ?, ?, ?)
            """, (p["id"], dst_photo, cv_res.get("annotated_path"), cv_res["summary"]))

    conn.commit()
    conn.close()


def seed_sample_project(cv_analyzer_fn):
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) as c FROM drawings")
    if cur.fetchone()["c"] > 0:
        conn.close()
        attach_missing_sample_photos(cv_analyzer_fn, force=False)
        return

    pdf_sample = None
    if os.path.isdir("sample_data"):
        for fn in os.listdir("sample_data"):
            if fn.lower().endswith(".pdf"):
                pdf_sample = os.path.join("sample_data", fn)
                break

    if not pdf_sample or not os.path.exists(pdf_sample):
        conn.close()
        return

    with open(pdf_sample, "rb") as f:
        img_path, w, h = convert_pdf_or_image(f.read(), "BD_DREAM_1NP.pdf")

    cur.execute(
        "INSERT INTO drawings (name, image_path, width, height) VALUES (?, ?, ?, ?)",
        ("BD DREAM – Půdorys 1.NP (Vzorový projekt)", img_path, w, h),
    )
    drawing_id = cur.lastrowid

    sample_pins = [
        {
            "pin_number": 1,
            "x_rel": 0.585, "y_rel": 0.305,
            "title": "Výtahová šachta VÝT. – kotvení vodítek",
            "profese": "Výtahy",
            "status": "výhrada",
            "sub_comment": "Nutno zkontrolovat svislost betonové šachty a olovnice před finálním dotažením konzol.",
            "proposed_deadline": "2026-12-18",
            "modification_req": "Doplnit chemické kotvy na horní konzole v 1.NP.",
            "progress_pct": 65,
            "work_report": "Osazeny vodicí lišty a distanční rozpěry v šachtě, nataženy olovnice.",
            "extra_notes": "Revize kotvení objednána na pátek.",
        },
        {
            "pin_number": 2,
            "x_rel": 0.435, "y_rel": 0.310,
            "title": "Zádveří 1.0.0 – pohon a nadpraží vstupu",
            "profese": "Elektro",
            "status": "kolize",
            "sub_comment": "Kabeláž pohonu dveří koliduje s ostěním / dočasným lešením.",
            "proposed_deadline": "2026-12-15",
            "modification_req": "Posunout přívodní krabici o 150 mm vpravo nad překlad.",
            "progress_pct": 40,
            "work_report": "Namontována nosná kolejnice pohonu, probíhá příprava elektroinstalace.",
            "extra_notes": "Nutná koordinace se zámečníkem.",
        },
        {
            "pin_number": 3,
            "x_rel": 0.145, "y_rel": 0.305,
            "title": "Byt B.1.1.0 (1.1.5 Obýv. p.) – strojní omítky Baumit",
            "profese": "Omítky",
            "status": "OK",
            "sub_comment": "Zdivo Porotherm napenetrováno, omítníky osazeny v rovině.",
            "proposed_deadline": "2026-12-12",
            "modification_req": "",
            "progress_pct": 85,
            "work_report": "Strojní nanášení jádrové omítky na obvodové zdivo, stahování latí.",
            "extra_notes": "Vlhkost v normě, větrání zajištěno.",
        },
        {
            "pin_number": 4,
            "x_rel": 0.650, "y_rel": 0.640,
            "title": "Jižní fasáda B.1.3.0 / B.1.4.0 – lešení a výplně otvorů",
            "profese": "Fasáda a okna",
            "status": "vyžaduje upřesnění",
            "sub_comment": "Upřesnit detail napojení oplechování parapetů na systémové lešení.",
            "proposed_deadline": "2026-12-20",
            "modification_req": "Doložit kladečský plán kotvení fasádního lešení.",
            "progress_pct": 70,
            "work_report": "Osazeny hliníkové rámy HS portálů, ochranná fólie nalepena, probíhá montáž fasády.",
            "extra_notes": "Kontrola BOZP na lávkách lešení provedena.",
        },
    ]

    for sp in sample_pins:
        cur.execute("""
            INSERT INTO pins (
                drawing_id, pin_number, x_rel, y_rel, title, profese, status,
                sub_comment, proposed_deadline, modification_req,
                progress_pct, work_report, extra_notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            drawing_id, sp["pin_number"], sp["x_rel"], sp["y_rel"], sp["title"], sp["profese"], sp["status"],
            sp["sub_comment"], sp["proposed_deadline"], sp["modification_req"],
            sp["progress_pct"], sp["work_report"], sp["extra_notes"],
        ))

    conn.commit()
    conn.close()
    attach_missing_sample_photos(cv_analyzer_fn, force=True)
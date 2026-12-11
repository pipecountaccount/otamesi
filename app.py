import base64
import csv
import hashlib
import io
import re
import zipfile
from datetime import datetime
from html import escape

import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, ImageDraw
from ultralytics import YOLO
from streamlit_image_coordinates import streamlit_image_coordinates

from data_manager import (
    add_location,
    append_result,
    delete_result,
    delete_results,
    delete_locations,
    import_locations_from_csv,
    load_locations,
    load_results,
    safe_filename_part,
    CSV_PATH,
    DATA_DIR,
)

# -------------------------------------------------
# 1. 初期設定とモデルロード
# -------------------------------------------------
st.set_page_config(page_title="ＰＩＮＥＡＰＰＬＥ竹 Pipe Counter", layout="wide")


@st.cache_resource
def load_model():
    return YOLO("last_openvino_model")


TARGET_SIZE = 960

# -------------------------------------------------
# 2. Session State
# -------------------------------------------------
DEFAULTS = {
    "phase": "upload",
    "mask_rects": [],
    "temp_point": None,
    "last_processed_click": None,
    "points": [],
    "auto_boxes": None,
    "current_upload_id": None,
    "saved_zip_data": None,
    "saved_filename": None,
    "saved_message": None,
    "location_import_message": None,
    "zip_downloaded": False,
    "flash_message": None,
    "flash_kind": "success",
    "authenticated": False,
    "upload_bytes": None,
    "upload_name": None,
    "upload_widget_version": 0,
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# -------------------------------------------------
# 3. 便利関数
# -------------------------------------------------
def apply_masks(img, rects):
    """画像に黒塗りのマスクを適用する"""
    draw = ImageDraw.Draw(img)
    for rect in rects:
        draw.rectangle(rect, fill="black")
    return img


def resize_with_aspect_ratio(img, target_max_side):
    """アスペクト比を維持してリサイズする"""
    w, h = img.size
    if w <= 0 or h <= 0:
        return img
    scale = target_max_side / max(w, h)
    new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
    return img.resize(new_size, Image.Resampling.LANCZOS)


def reset_current_image(clear_upload=True):
    """次の画像に進むため、画像ごとの状態を初期化する"""
    st.session_state.phase = "upload"
    st.session_state.mask_rects = []
    st.session_state.temp_point = None
    st.session_state.last_processed_click = None
    st.session_state.points = []
    st.session_state.auto_boxes = None
    st.session_state.current_upload_id = None
    if clear_upload:
        st.session_state.upload_bytes = None
        st.session_state.upload_name = None
        st.session_state.upload_widget_version += 1
    st.session_state.saved_zip_data = None
    st.session_state.saved_filename = None
    st.session_state.saved_message = None
    st.session_state.zip_downloaded = False


def set_flash(message, kind="success"):
    st.session_state.flash_message = message
    st.session_state.flash_kind = kind


def show_flash():
    message = st.session_state.get("flash_message")
    if message:
        kind = st.session_state.get("flash_kind", "success")
        if kind == "error":
            st.error(message)
        elif kind == "warning":
            st.warning(message)
        else:
            st.success(message)
        st.session_state.flash_message = None


def clear_flash_on_page_change():
    """別画面へ移動したとき、直前画面の通知を持ち越さない。"""
    st.session_state.flash_message = None


def clear_detection_data_after_download():
    """ZIPのダウンロード操作後、検出結果だけを消去し、場所一覧は保持する。"""
    if CSV_PATH.exists():
        CSV_PATH.unlink()
    reports_dir = DATA_DIR / "reports"
    if reports_dir.exists():
        for report_file in reports_dir.glob("*.html"):
            report_file.unlink()
    st.session_state.zip_downloaded = True
    set_flash("ZIPのダウンロード操作を受け付けました。検出結果データを消去しました（過去の場所は保持しています）。")


def make_html_report(record, image_bytes=None):
    """画像をHTML内に埋め込んだ、単体で閲覧できるレポートを作成する"""
    image_section = ""
    if image_bytes:
        encoded_image = base64.b64encode(image_bytes).decode("ascii")
        image_section = (
            '<h2>検出結果の画像</h2>'
            f'<img src="data:image/png;base64,{encoded_image}" alt="検出結果の画像">'
        )
    else:
        image_section = "<p>この記録には検出結果画像が保存されていません。</p>"
    rows = [
        ("日時", record.get("日時", "")),
        ("グループ", record.get("グループ", "")),
        ("場所", record.get("場所", "")),
        ("AI検出数", record.get("AI検出数", "")),
        ("手動追加数", record.get("手動追加数", "")),
        ("最終合計", f'{record.get("最終合計", "")} 本'),
        ("備考", record.get("備考", "")),
    ]
    table_rows = "\n".join(
        f"<tr><th>{escape(str(key))}</th><td>{escape(str(value))}</td></tr>"
        for key, value in rows
    )
    return f"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ＰＩＮＥＡＰＰＬＥ竹 検出結果レポート</title>
<style>
body {{ font-family: sans-serif; max-width: 1760px; margin: 22px auto; padding: 0 18px; color: #222; font-size: 14px; }}
h1 {{ border-bottom: 3px solid #65a30d; padding-bottom: 8px; font-size: 1.45rem; }}
.records-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 540px), 1fr)); gap: 20px; align-items: start; }}
section.record {{ min-width: 0; margin: 0; padding: 14px; border: 2px solid #9ca3af; border-radius: 10px; page-break-inside: avoid; background: #fff; }}
section.record h2 {{ margin: 0 0 12px; padding-bottom: 9px; border-bottom: 2px solid #64748b; font-size: 1.15rem; }}
.record-content {{ display: grid; grid-template-columns: minmax(0, 1.05fr) minmax(0, 0.95fr); gap: 12px; align-items: start; }}
.record-table, .record-image {{ min-width: 0; }}
table {{ border-collapse: collapse; width: 100%; table-layout: fixed; margin: 0; font-size: 12px; overflow-wrap: anywhere; }}
th, td {{ border: 1px solid #cbd5e1; padding: 5px 6px; text-align: left; }}
th {{ width: 38%; background: #f3f4f6; }}
.record-image h3 {{ margin: 0 0 8px; font-size: 0.95rem; }}
.record-image img {{ display: block; width: 100%; max-width: 100%; max-height: 310px; object-fit: contain; margin: 0; border: 1px solid #ddd; }}
.record-image p {{ margin: 0; font-size: 12px; color: #666; }}
@media (max-width: 700px) {{
  .records-grid {{ grid-template-columns: 1fr; }}
  .record-content {{ grid-template-columns: 1fr; }}
}}
@media print {{
  body {{ max-width: none; }}
  .records-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }}
  section.record {{ break-inside: avoid; }}
}}
.total {{ font-size: 1.5rem; font-weight: bold; }}
</style>
</head>
<body>
<h1>ＰＩＮＥＡＰＰＬＥ竹 検出結果レポート</h1>
<p class="total">最終合計：{escape(str(record.get("最終合計", "")))} 本</p>
<h2>検出情報</h2>
<table>{table_rows}</table>
{image_section}
</body>
</html>"""


def export_basename(record):
    """日付・時刻・グループ名を使ったファイル名を作成する。"""
    raw_datetime = str(record.get("日時", "")).strip()
    # 新形式: YYYYMMDD_HHMMSS -> YYYY-MM-DD_HH-MM-SS
    if len(raw_datetime) >= 15 and raw_datetime[:8].isdigit():
        date_part = f"{raw_datetime[:4]}-{raw_datetime[4:6]}-{raw_datetime[6:8]}"
        time_part = raw_datetime[9:15].replace(":", "")
        if time_part.isdigit():
            time_part = f"{time_part[:2]}-{time_part[2:4]}-{time_part[4:6]}"
        else:
            time_part = safe_filename_part(time_part, "no_time")
    else:
        try:
            parsed = datetime.fromisoformat(raw_datetime)
            date_part = parsed.strftime("%Y-%m-%d")
            time_part = parsed.strftime("%H-%M-%S")
        except ValueError:
            date_part = safe_filename_part(raw_datetime, "no_date")
            time_part = "no_time"
    group_part = safe_filename_part(record.get("グループ", ""), "no_group")
    return f"{date_part}_{time_part}_{group_part}"


def make_all_html_report(records):
    """保存済み全レコードを、左の記録ナビゲーションから移動できるHTMLにする。"""
    sections = []
    nav_links = []

    for number, record in enumerate(records, start=1):
        record_id = f"record-{number}"
        date_text = escape(str(record.get("日時", "")))
        group_text = escape(str(record.get("グループ", "")))
        location_text = escape(str(record.get("場所", "")))

        rows = [
            ("日時", record.get("日時", "")),
            ("グループ", record.get("グループ", "")),
            ("場所", record.get("場所", "")),
            ("AI検出数", record.get("AI検出数", "")),
            ("手動追加数", record.get("手動追加数", "")),
            ("最終合計", f'{record.get("最終合計", "")} 本'),
            ("備考", record.get("備考", "")),
        ]
        table_rows = "\n".join(
            f"<tr><th>{escape(str(key))}</th><td>{escape(str(value))}</td></tr>"
            for key, value in rows
        )

        image_bytes = get_saved_image_bytes(record)
        if image_bytes:
            encoded_image = base64.b64encode(image_bytes).decode("ascii")
            image_html = (
                '<div class="record-image"><h3>検出結果の画像</h3>'
                f'<img alt="検出結果の画像" src="data:image/png;base64,{encoded_image}"></div>'
            )
        else:
            image_html = (
                '<div class="record-image"><h3>検出結果の画像</h3>'
                '<p>この記録には検出結果画像が保存されていません。</p></div>'
            )

        nav_links.append(
            f'<a href="#{record_id}"><strong>記録 {number}</strong>'
            f'<span>{date_text}</span><span>{location_text}</span></a>'
        )
        sections.append(
            f'<section class="record" id="{record_id}">'
            f'<h2>記録 {number}</h2>'
            f'<div class="record-content">'
            f'<div class="record-table"><table>{table_rows}</table></div>'
            f'{image_html}</div></section>'
        )

    body = "\n".join(sections) if sections else "<p>保存データはありません。</p>"
    navigation = "\n".join(nav_links) if nav_links else "<p>記録はありません。</p>"

    return f"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ＰＩＮＥＡＰＰＬＥ竹 保存データ一覧</title>
<style>
* {{ box-sizing: border-box; }}
html {{ scroll-behavior: smooth; scroll-padding-top: 18px; }}
body {{ margin: 0; color: #222; font-family: sans-serif; font-size: 14px; background: #f8fafc; }}
.page-layout {{ display: grid; grid-template-columns: 250px minmax(0, 1fr); min-height: 100vh; }}
.sidebar {{ position: sticky; top: 0; height: 100vh; overflow-y: auto; padding: 20px 14px; background: #eef2f7; border-right: 1px solid #cbd5e1; }}
.sidebar h2 {{ margin: 0 0 8px; font-size: 1.1rem; }}
.sidebar .count {{ color: #555; margin: 0 0 14px; }}
.sidebar a {{ display: block; margin: 8px 0; padding: 10px; border: 1px solid #cbd5e1; border-radius: 7px; background: white; color: #1d4ed8; text-decoration: none; overflow-wrap: anywhere; }}
.sidebar a:hover {{ background: #e0f2fe; }}
.sidebar a span {{ display: block; margin-top: 4px; color: #475569; font-size: 12px; }}
main {{ min-width: 0; max-width: 1500px; width: 100%; margin: 0 auto; padding: 22px; }}
h1 {{ border-bottom: 3px solid #65a30d; padding-bottom: 9px; font-size: 1.5rem; }}
.record {{ margin: 22px 0; padding: 16px; border: 2px solid #9ca3af; border-radius: 10px; background: white; scroll-margin-top: 16px; break-inside: avoid; }}
.record h2 {{ margin: 0 0 14px; padding-bottom: 9px; border-bottom: 2px solid #64748b; font-size: 1.15rem; }}
.record-content {{ display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 18px; align-items: start; }}
.record-table, .record-image {{ min-width: 0; }}
table {{ border-collapse: collapse; width: 100%; table-layout: fixed; margin: 0; font-size: 13px; overflow-wrap: anywhere; }}
th, td {{ border: 1px solid #cbd5e1; padding: 7px 8px; text-align: left; }}
th {{ width: 36%; background: #f3f4f6; }}
.record-image h3 {{ margin: 0 0 8px; font-size: 1rem; }}
.record-image img {{ display: block; width: 100%; max-height: 520px; object-fit: contain; object-position: top left; border: 1px solid #ddd; }}
.record-image p {{ color: #666; }}
@media (max-width: 850px) {{
  .page-layout {{ grid-template-columns: 1fr; }}
  .sidebar {{ position: relative; height: auto; max-height: 260px; border-right: 0; border-bottom: 1px solid #cbd5e1; }}
  main {{ padding: 14px; }}
  .record-content {{ grid-template-columns: 1fr; }}
}}
@media print {{
  .page-layout {{ display: block; }}
  .sidebar {{ display: none; }}
  main {{ max-width: none; padding: 0; }}
  .record-content {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  .record {{ break-inside: avoid; }}
}}
</style>
</head>
<body>
<div class="page-layout">
  <aside class="sidebar">
    <h2>記録一覧</h2>
    <p class="count">保存件数：{len(records)} 件</p>
    {navigation}
  </aside>
  <main>
    <h1>ＰＩＮＥＡＰＰＬＥ竹 検出結果一覧</h1>
    <p>左側の記録名を押すと、該当する記録まで移動します。</p>
    {body}
  </main>
</div>
</body>
</html>"""



def open_html_in_new_tab(label, html_text, key):
    """HTMLをBlob URLとして生成し、クリック操作で別タブに開く。"""
    encoded = base64.b64encode(html_text.encode("utf-8")).decode("ascii")
    components.html(
        f"""
        <a id="{escape(key)}" href="#" style="font-size:16px;">
            {escape(label)}
        </a>
        <script>
        const link = document.getElementById("{escape(key)}");
        link.addEventListener("click", function(event) {{
            event.preventDefault();
            const binary = atob("{encoded}");
            const bytes = new Uint8Array(binary.length);
            for (let i = 0; i < binary.length; i++) {{
                bytes[i] = binary.charCodeAt(i);
            }}
            const blob = new Blob([bytes], {{type: "text/html;charset=utf-8"}});
            const url = URL.createObjectURL(blob);
            window.open(url, "_blank", "noopener");
        }});
        </script>
        """,
        height=42,
    )


def get_saved_image_bytes(record):
    """保存済みの個別HTMLから、埋め込まれた判定画像を取り出す。"""
    reports_dir = DATA_DIR / "reports"
    legacy_dt = safe_filename_part(record.get("日時", ""), "no_date")
    legacy_loc = safe_filename_part(record.get("場所", ""), "no_location")
    current_base = export_basename(record)
    candidates = [
        reports_dir / f"{current_base}.html",
        reports_dir / f"{legacy_dt}_{legacy_loc}.html",
        reports_dir / f"{current_base.rsplit('_', 1)[0]}.html",
    ]
    for report_path in candidates:
        if report_path.exists():
            try:
                old_html = report_path.read_text(encoding="utf-8")
                match = re.search(r'src="data:image/png;base64,([^"]+)"', old_html)
                if match:
                    return base64.b64decode(match.group(1))
            except (OSError, ValueError):
                pass
    return None


def update_saved_record(record_index, updated_record, image_bytes=None):
    """CSVの指定行を更新し、個別HTMLレポートも更新する。"""
    records = load_results()
    if record_index < 0 or record_index >= len(records):
        return False

    records[record_index] = updated_record
    fields = [
        "日時", "グループ", "場所", "AI検出数",
        "手動追加数", "最終合計", "備考", "画像ファイル名"
    ]
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(CSV_PATH, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)

    if image_bytes:
        reports_dir = DATA_DIR / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        report_path = reports_dir / f"{export_basename(updated_record)}.html"
        report_path.write_text(
            make_html_report(updated_record, image_bytes), encoding="utf-8"
        )
    return True


def create_export_zip(record, html_text):
    """統合CSVと全保存データのHTMLをZIPにまとめる。"""
    zip_buffer = io.BytesIO()
    csv_bytes = CSV_PATH.read_bytes() if CSV_PATH.exists() else b""
    base_name = export_basename(record)
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(f"{base_name}.csv", csv_bytes)
        archive.writestr(f"{base_name}.html", html_text.encode("utf-8"))
    return zip_buffer.getvalue()


def create_saved_record_export(record):
    """統合CSVと、保存済み全レコードのHTMLをダウンロードする。"""
    return create_export_zip(record, make_all_html_report(load_results()))


# 4. ログイン
# -------------------------------------------------
def get_login_credentials():
    """Streamlit secretsが設定されていれば優先し、未設定時は仮ログインを使用。"""
    try:
        user_id = st.secrets["a"]
        password = st.secrets["a"]
        return str(user_id), str(password), False
    except Exception:
        return "admin", "pineapple123", True


if not st.session_state.authenticated:
    st.title("ＰＩＮＥＡＰＰＬＥ竹")
    st.subheader("ログイン")
    with st.form("login_form"):
        entered_id = st.text_input("ユーザーID")
        entered_password = st.text_input("パスワード", type="password")
        submitted = st.form_submit_button("ログイン", type="primary", use_container_width=True)
    if submitted:
        correct_id, correct_password, is_demo = get_login_credentials()
        if entered_id == correct_id and entered_password == correct_password:
            st.session_state.authenticated = True
            st.rerun()
        else:
            st.error("ユーザーIDまたはパスワードが正しくありません。")
    _, _, demo_mode = get_login_credentials()
    if demo_mode:
        st.caption("初期ログイン：ユーザーID admin / パスワード pineapple123")
        st.warning("仮ログイン設定です。公開運用前にSecretsで必ず変更してください。")
    st.stop()

model = load_model()
page = st.sidebar.radio(
    "画面",
    ["画像を判定する", "保存データを確認する", "場所の管理"],
    key="main_page_navigation",
    on_change=clear_flash_on_page_change,
)
if st.sidebar.button("ログアウト"):
    st.session_state.authenticated = False
    st.rerun()

st.markdown(
    """
    <style>
    /* ページ上端に余裕を持たせ、最初の画面のタイトルが切れないようにする */
    .block-container {
        padding-top: 2.5rem !important;
        padding-bottom: 6rem !important;
        max-width: 1400px;
    }
    div[data-testid="stVerticalBlock"] {gap: 0.55rem;}
    </style>
    """,
    unsafe_allow_html=True,
)
if page == "画像を判定する" and st.session_state.phase == "detect":
    # 検出結果画面だけアップロード欄を隠す。他画面の表示には影響させない。
    st.markdown(
        """
        <style>
        div[data-testid="stFileUploader"] {display: none;}
        </style>
        """,
        unsafe_allow_html=True,
    )
else:
    st.title("ＰＩＮＥＡＰＰＬＥ竹")
    if page == "画像を判定する":
        show_flash()


# -------------------------------------------------
# 5. 場所の管理画面（検出・保存データ画面から独立）
# -------------------------------------------------
if page == "場所の管理":
    st.header("場所の管理")
    show_flash()

    st.subheader("場所を追加")
    with st.form("add_location_form", clear_on_submit=True):
        new_location = st.text_input("追加する場所の名前", placeholder="例：倉庫A")
        add_submitted = st.form_submit_button("場所を追加", type="primary")
    if add_submitted:
        cleaned = new_location.strip()
        if not cleaned:
            st.error("場所の名前を入力してください。")
        else:
            existing = load_locations()
            if cleaned in existing:
                st.warning("その場所はすでに登録されています。")
            else:
                add_location(cleaned)
                set_flash(f"場所「{cleaned}」を追加しました。")
                st.rerun()

    st.divider()
    st.subheader("場所をCSVから一括登録")
    st.caption("CSVの「場所」列、または1列目に場所を記入してください。")
    locations_csv = st.file_uploader(
        "場所一覧のCSVファイル", type=["csv"], key="locations_csv_uploader"
    )
    if locations_csv is not None and st.button("CSVの場所を登録する", key="import_locations_button"):
        try:
            added, total = import_locations_from_csv(locations_csv.getvalue())
            set_flash(f"{total}件の場所を読み込みました。新規登録は{added}件です。")
            st.rerun()
        except Exception as exc:
            st.error(f"CSVを読み込めませんでした: {exc}")

    st.divider()
    saved_locations = load_locations()
    with st.expander("登録済みの場所", expanded=True):
        st.caption(f"現在 {len(saved_locations)} 件の場所が登録されています。")
        if saved_locations:
            st.dataframe(
                [{"登録済みの場所": location} for location in saved_locations],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("登録済みの場所はありません。")

    st.divider()
    st.subheader("場所の削除")
    if saved_locations:
        selected_locations = st.multiselect(
            "削除する場所を複数選択してください",
            options=saved_locations,
            key="locations_to_delete",
        )
        if st.button(
            "🗑️ 選択した場所をまとめて削除",
            disabled=not selected_locations,
        ):
            removed = delete_locations(selected_locations)
            st.session_state.pop("locations_to_delete", None)
            set_flash(f"場所を{removed}件削除しました。")
            st.rerun()
    else:
        st.caption("削除できる場所はありません。")
    st.stop()


# -------------------------------------------------
# 6. 保存データ確認画面
# -------------------------------------------------
if page == "保存データを確認する":
    st.header("保存データの確認")
    show_flash()
    records = load_results()

    if not records:
        st.info("まだ保存データがありません。画像を判定して保存してください。")
    else:
        indexed_records = list(enumerate(records))
        indexed_records.reverse()
        labels = [
            f'{r.get("日時", "")} | {r.get("グループ", "")} | '
            f'{r.get("場所", "")} | {r.get("最終合計", "")}本'
            for _, r in indexed_records
        ]
        st.subheader("保存データ一覧")
        st.caption(f"保存されている全 {len(records)} 件を確認できます。")
        selected = st.selectbox(
            "詳細を確認するデータ",
            range(len(indexed_records)),
            format_func=lambda i: labels[i],
        )
        original_index, record = indexed_records[selected]
        st.subheader("選択したデータの内容")
        # 既存CSVの列構成に左右されず、記録番号を表示用に付与する。
        record_table = {
            "日時": record.get("日時", ""),
            "グループ": record.get("グループ", ""),
            "場所": record.get("場所", ""),
            "AI検出数": record.get("AI検出数", ""),
            "手動追加数": record.get("手動追加数", ""),
            "最終合計": record.get("最終合計", ""),
            "備考": record.get("備考", ""),
            "記録": f"記録{original_index + 1}",
        }
        st.dataframe([record_table], use_container_width=True, hide_index=True)

        st.subheader("保存データの編集")
        saved_image_bytes = get_saved_image_bytes(record)
        # 狭い画面では画像の下に編集フォームを配置する。
        st.markdown(
            """
            <style>
            @media (max-width: 1100px) {
                .st-key-saved_record_editor_layout [data-testid="stHorizontalBlock"] {
                    flex-direction: column !important;
                    align-items: stretch !important;
                    gap: 1rem !important;
                }
                .st-key-saved_record_editor_layout [data-testid="column"] {
                    width: 100% !important;
                    min-width: 100% !important;
                    flex: 1 1 100% !important;
                }
            }
            </style>
            """,
            unsafe_allow_html=True,
        )
        with st.container(key="saved_record_editor_layout"):
            image_col, edit_col = st.columns([1.3, 1], gap="large")

            with image_col:
                if saved_image_bytes:
                    # 編集欄と並べて確認できるよう、画像の表示幅を制限する
                    st.image(
                        saved_image_bytes,
                        caption="保存済みの判定結果画像",
                        width=520,
                    )
                else:
                    st.info("この記録には判定結果画像が残っていないため、画像を表示できません。")

            with edit_col:
                with st.form(key=f"edit_saved_record_{original_index}"):
                    edit_group = st.text_input(
                        "グループ", value=str(record.get("グループ", "")),
                        key=f"edit_group_{original_index}",
                    )
                    edit_location = st.text_input(
                        "場所", value=str(record.get("場所", "")),
                        key=f"edit_location_{original_index}",
                    )
                    edit_ai_count = st.number_input(
                        "AI検出数", min_value=0, step=1,
                        value=max(0, int(record.get("AI検出数") or 0)),
                        key=f"edit_ai_{original_index}",
                    )
                    edit_manual_count = st.number_input(
                        "手動追加数", min_value=0, step=1,
                        value=max(0, int(record.get("手動追加数") or 0)),
                        key=f"edit_manual_{original_index}",
                    )
                    edit_comment = st.text_area(
                        "備考", value=str(record.get("備考", "")),
                        key=f"edit_comment_{original_index}",
                        height=110,
                    )
                    st.caption(f"最終合計：{int(edit_ai_count) + int(edit_manual_count)} 本")
                    save_edit = st.form_submit_button("変更内容を保存", type="primary")

        if save_edit:
            if not edit_group.strip() or not edit_location.strip():
                st.error("グループと場所を入力してください。")
            else:
                updated_record = dict(record)
                updated_record.update({
                    "グループ": edit_group.strip(),
                    "場所": edit_location.strip(),
                    "AI検出数": int(edit_ai_count),
                    "手動追加数": int(edit_manual_count),
                    "最終合計": int(edit_ai_count) + int(edit_manual_count),
                    "備考": edit_comment.strip(),
                })
                if update_saved_record(original_index, updated_record, saved_image_bytes):
                    add_location(edit_location.strip())
                    set_flash("保存データを更新しました。")
                    st.rerun()
                else:
                    st.error("保存データを更新できませんでした。")

        all_html_text = make_all_html_report(records)
        open_html_in_new_tab("🌐 HTMLを別タブで確認する", all_html_text, "saved_html_tab")
        export_data = create_saved_record_export(record)
        export_name = export_basename(record)
        st.download_button(
            "⬇️ 全保存データのCSVとHTMLをダウンロード",
            data=export_data,
            file_name=f"{export_name}_全データ.zip",
            mime="application/zip",
            type="primary",
            on_click="ignore",
        )

        st.divider()
        st.subheader("保存データの一括削除")
        deletion_choices = {
            f'{r.get("日時", "")} | {r.get("グループ", "")} | '
            f'{r.get("場所", "")} | {r.get("最終合計", "")}本（CSV行 {i + 1}）': i
            for i, r in enumerate(records)
        }
        selected_delete_labels = st.multiselect(
            "削除するデータを複数選択してください",
            options=list(deletion_choices.keys()),
            key="records_to_delete",
        )
        st.warning("選択したデータは統合CSVからまとめて削除されます。この操作は元に戻せません。")
        if st.button(
            "🗑️ 選択したデータをまとめて削除",
            type="secondary",
            disabled=not selected_delete_labels,
        ):
            delete_indices = [deletion_choices[label] for label in selected_delete_labels]
            if delete_results(delete_indices):
                set_flash(f"{len(delete_indices)}件の検出結果を削除しました。過去の場所は保持しています。")
                st.session_state.pop("records_to_delete", None)
                st.rerun()
            else:
                st.error("データを削除できませんでした。")

    st.caption(f"統合CSVの保存先: {CSV_PATH}")
    st.caption("上のダウンロードボタンから、CSVとHTMLをセットで取得できます。")
    st.stop()


# -------------------------------------------------
# 6. 画像アップロード
# -------------------------------------------------
upload_key = f"pipe_image_uploader_{st.session_state.upload_widget_version}"
uploaded_file = st.file_uploader(
    "パイプの画像を選択してください",
    type=["jpg", "jpeg", "png"],
    key=upload_key,
)
if uploaded_file is not None:
    st.session_state.upload_bytes = uploaded_file.getvalue()
    st.session_state.upload_name = uploaded_file.name

upload_bytes = st.session_state.upload_bytes
if upload_bytes:
    upload_id = hashlib.sha256(upload_bytes).hexdigest()

    if st.session_state.current_upload_id != upload_id:
        reset_current_image(clear_upload=False)
        st.session_state.current_upload_id = upload_id

    original_image = Image.open(io.BytesIO(upload_bytes)).convert("RGB")
    base_image = resize_with_aspect_ratio(original_image, TARGET_SIZE)
    display_width, display_height = base_image.size

    # -------------------------------------------------
    # PHASE: UPLOAD
    # -------------------------------------------------
    if st.session_state.phase == "upload":
        st.image(base_image, caption="アップロード画像", width=460)
        col1, col2 = st.columns(2)
        with col1:
            if st.button("✂️ 検出エリアを編集（除外設定）", use_container_width=True):
                st.session_state.phase = "edit"
                set_flash("除外エリアの編集画面に切り替えました。")
                st.rerun()
        with col2:
            if st.button("🚀 パイプを検出開始", type="primary", use_container_width=True):
                st.session_state.phase = "detect"
                set_flash("検出画面に切り替えました。")
                st.rerun()

    # -------------------------------------------------
    # PHASE: EDIT
    # -------------------------------------------------
    elif st.session_state.phase == "edit":
        st.subheader("除外エリアの設定（2点クリックで四角形を作成）")
        edit_img = apply_masks(base_image.copy(), st.session_state.mask_rects)

        if st.session_state.temp_point:
            draw = ImageDraw.Draw(edit_img)
            tx, ty = st.session_state.temp_point
            draw.ellipse([tx - 8, ty - 8, tx + 8, ty + 8], fill="red")

        coords = streamlit_image_coordinates(
            edit_img, key="mask_editor", width=display_width
        )
        if coords:
            curr_c = (coords["x"], coords["y"])
            if curr_c != st.session_state.last_processed_click:
                st.session_state.last_processed_click = curr_c
                if st.session_state.temp_point is None:
                    st.session_state.temp_point = curr_c
                else:
                    p1 = st.session_state.temp_point
                    p2 = curr_c
                    rect = (
                        min(p1[0], p2[0]),
                        min(p1[1], p2[1]),
                        max(p1[0], p2[0]),
                        max(p1[1], p2[1]),
                    )
                    st.session_state.mask_rects.append(rect)
                    st.session_state.temp_point = None
                st.rerun()

        col1, col2, col3 = st.columns(3)
        with col1:
            if st.button("✅ 確定して検出へ", type="primary"):
                st.session_state.phase = "detect"
                set_flash("検出画面に切り替えました。")
                st.rerun()
        with col2:
            if st.button("↩️ 1つ戻す"):
                if st.session_state.mask_rects:
                    st.session_state.mask_rects.pop()
                    set_flash("最後に追加した除外エリアを1つ戻しました。")
                else:
                    set_flash("戻せる除外エリアはありません。", "warning")
                st.rerun()
        with col3:
            if st.button("❌ キャンセル"):
                st.session_state.phase = "upload"
                set_flash("除外エリアの編集をキャンセルしました。")
                st.rerun()

    # -------------------------------------------------
    # PHASE: DETECT
    # -------------------------------------------------
    elif st.session_state.phase == "detect":
        if st.session_state.auto_boxes is None:
            inference_img = apply_masks(base_image.copy(), st.session_state.mask_rects)
            with st.spinner("AIがパイプを検出中..."):
                results = model.predict(
                    inference_img, conf=0.5, max_det=2000, verbose=False
                )
                st.session_state.auto_boxes = [
                    box.xyxy[0].cpu().numpy().tolist()
                    for box in results[0].boxes
                ]

        # 上段：左に操作パネル、右に判定結果画像
        control_col, image_col = st.columns([1, 1.45], gap="medium")

        with control_col:
            pointer_size = st.slider(
                "ポイントサイズ", min_value=4, max_value=30,
                value=13, step=1,
                help="画像上に表示する検出ポイントの大きさ",
                key="detect_pointer_size",
            )
            mode = st.radio(
                "操作", ["📍 ポイント追加", "🧽 消しゴム"],
                horizontal=True, label_visibility="collapsed",
                key="detect_edit_mode",
            )
            if st.button("🔄 手動追加分を全リセット", use_container_width=True):
                st.session_state.points = []
                st.rerun()

        erase_threshold = max(12, pointer_size * 2)

        display_np = np.array(base_image.copy())
        for rect in st.session_state.mask_rects:
            cv2.rectangle(
                display_np, (int(rect[0]), int(rect[1])),
                (int(rect[2]), int(rect[3])), (40, 40, 40), -1,
            )
        for x1, y1, x2, y2 in st.session_state.auto_boxes:
            cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
            cv2.circle(display_np, (cx, cy), pointer_size, (255, 255, 0), -1)
            cv2.circle(display_np, (cx, cy), pointer_size + 1, (0, 0, 0), 1)
        for px, py in st.session_state.points:
            cv2.circle(display_np, (int(px), int(py)), pointer_size, (255, 0, 0), -1)
            cv2.circle(display_np, (int(px), int(py)), pointer_size + 1, (255, 255, 255), 1)

        total_pipes = len(st.session_state.auto_boxes) + len(st.session_state.points)

        with image_col:
            st.success(
                f"合計：{total_pipes}本（AI自動：{len(st.session_state.auto_boxes)} / "
                f"手動追加：{len(st.session_state.points)}）"
            )
            # 画像をカラム幅に合わせて表示し、コンポーネントが返す
            # 実際の表示幅・高さを使って元画像座標へ換算する。
            # 固定幅520pxによる画面幅・ブラウザ倍率依存のずれを避ける。
            fix_coords = streamlit_image_coordinates(
                Image.fromarray(display_np),
                key="manual_fix",
                use_column_width="always",
            )

        # 下段：保存項目を画面幅いっぱいに配置
        locations = load_locations()
        group_col, location_col = st.columns([0.8, 1.2])
        with group_col:
            group_name = st.text_input("グループ", value="A")
        with location_col:
            location_name = st.selectbox(
                "場所",
                options=locations,
                index=None,
                placeholder="場所を入力／過去の場所から選択",
                accept_new_options=True,
                key="location_input_or_select",
            )
        user_comment = st.text_input("備考（任意）", placeholder="備考")

        if st.button("💾 判定結果を保存", type="primary", use_container_width=True):
            if not group_name.strip():
                st.error("グループ名を入力してください。")
            elif not location_name or not str(location_name).strip():
                st.error("場所を入力するか、過去の場所を選択してください。")
            else:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                record = {
                    "日時": timestamp,
                    "グループ": group_name.strip(),
                    "場所": str(location_name).strip(),
                    "AI検出数": len(st.session_state.auto_boxes),
                    "手動追加数": len(st.session_state.points),
                    "最終合計": total_pipes,
                    "備考": user_comment.strip(),
                }
                append_result(record)
                add_location(str(location_name).strip())

                image_buffer = io.BytesIO()
                Image.fromarray(display_np).save(image_buffer, format="PNG")
                html_text = make_html_report(record, image_buffer.getvalue())
                reports_dir = DATA_DIR / "reports"
                reports_dir.mkdir(parents=True, exist_ok=True)
                internal_name = export_basename(record)
                (reports_dir / f"{internal_name}.html").write_text(
                    html_text, encoding="utf-8"
                )

                st.session_state.saved_zip_data = create_saved_record_export(record)
                st.session_state.saved_filename = f"{export_basename(record)}.zip"
                st.session_state.zip_downloaded = False
                st.session_state.saved_message = "保存しました"
                st.rerun()

        if st.session_state.saved_message:
            st.success("保存しました")

        if st.button("⏮️ 次の画像へ", use_container_width=True):
            reset_current_image()
            set_flash("次の画像を選択してください。")
            st.rerun()

        if fix_coords:
            # streamlit-image-coordinates は表示画像上の座標と、
            # クリック時点の表示幅・高さを返す。元画像のサイズへX/Y別々に換算する。
            raw_x = float(fix_coords.get("x", 0))
            raw_y = float(fix_coords.get("y", 0))
            rendered_width = float(fix_coords.get("width") or display_width)
            rendered_height = float(fix_coords.get("height") or display_height)

            # 同じ場所を続けてクリックした場合も、別イベントとして処理する。
            click_signature = (
                round(raw_x, 3),
                round(raw_y, 3),
                fix_coords.get("unix_time", fix_coords.get("timestamp")),
            )
            if click_signature != st.session_state.last_processed_click:
                st.session_state.last_processed_click = click_signature

                scale_x = display_width / max(rendered_width, 1.0)
                scale_y = display_height / max(rendered_height, 1.0)
                curr_p = (
                    int(round(raw_x * scale_x)),
                    int(round(raw_y * scale_y)),
                )
                curr_p = (
                    min(max(curr_p[0], 0), display_width - 1),
                    min(max(curr_p[1], 0), display_height - 1),
                )

                if "追加" in mode:
                    st.session_state.points.append(curr_p)
                else:
                    # クリック座標と検出枠・手動ポイントはすべて元画像座標系。
                    # 消しゴム半径も再スケーリングしない。
                    hit_detected = False
                    new_auto = []
                    for box in st.session_state.auto_boxes:
                        bx = (box[0] + box[2]) / 2
                        by = (box[1] + box[3]) / 2
                        dist = ((curr_p[0] - bx) ** 2 + (curr_p[1] - by) ** 2) ** 0.5
                        if dist <= erase_threshold and not hit_detected:
                            hit_detected = True
                            continue
                        new_auto.append(box)
                    st.session_state.auto_boxes = new_auto

                    if not hit_detected:
                        st.session_state.points = [
                            point for point in st.session_state.points
                            if (
                                (curr_p[0] - point[0]) ** 2
                                + (curr_p[1] - point[1]) ** 2
                            ) ** 0.5 > erase_threshold
                        ]
                st.rerun()

else:
    st.info("パイプの画像を1枚選択してください。")

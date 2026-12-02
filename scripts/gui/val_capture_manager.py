"""BU160MCF / pytelicam direct Val shooting GUI for 100 karuta classes.

Enter in the card ID entry validates IDs, records the left-to-right order
in the metadata CSV, captures one full-resolution PNG, and advances to the
next unshot row. Space also captures when not typing. The preview contains
center guide lines ONLY: saved original camera frames are unmodified.
No existing images are overwritten.

Run:
  uv run --no-sync python scripts/gui/val_capture_manager.py
"""
from __future__ import annotations

import base64
import csv
import os
import queue
import re
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import cv2

SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
from gui.capture_karuta_video import TeliCamera

ROOT = Path(__file__).resolve().parents[2]
COLORS = ("green20", "blue20", "pink20", "yellow20", "orange20")
KINDS = ("単札", "2札", "3札")
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp")
DISPLAY_COUNT = 20


def source_folder(color: str, kind: str) -> Path:
    base = ROOT / "data/raw" / color / "val"
    if kind == "単札":
        return base / "single/top/h03_s02"
    return base / "multi" / ("two_cards" if kind == "2札" else "three_cards")


def layout_file(color: str) -> Path:
    return ROOT / "data/metadata" / f"{color}_val_layouts.csv"


def card_ids(color: str) -> list[int]:
    path = ROOT / "data/metadata" / f"{color}_cards.csv"
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda item: item["group_id"])
    ids = [int(row["card_id"]) for row in rows]
    if len(ids) != 20 or len(set(ids)) != 20:
        raise ValueError(f"CSVの札番号が20個ではありません: {path}")
    return ids


def normalize_ids(text: str, count: int, allowed: set[int]) -> tuple[int, ...] | None:
    bits = [x for x in re.split(r"[\s,;、，]+", text.strip()) if x]
    if len(bits) != count:
        return None
    try:
        values = tuple(int(x) for x in bits)
    except ValueError:
        return None
    if len(set(values)) != count or any(x not in allowed for x in values):
        return None
    return values


def target_name(kind: str, index: int, color: str, extension: str = ".png") -> str:
    if kind == "単札":
        card = card_ids(color)[index - 1]
        return f"card_{card:03d}_top_h03_s02{extension}"
    name = "two" if kind == "2札" else "three"
    return f"{name}_{index}{extension}"


def indexed_photos(folder: Path, kind: str, index: int, color: str):
    raw = []
    final = []
    if not folder.is_dir():
        return raw, final
    expected_stem = Path(target_name(kind, index, color)).stem
    for file in folder.iterdir():
        if not file.is_file() or file.suffix.lower() not in IMAGE_EXTS:
            continue
        m = re.fullmatch(r"karuta_(\d+)", file.stem, re.I)
        if m and int(m.group(1)) == index:
            raw.append(file)
        if file.stem.lower() == expected_stem.lower():
            final.append(file)
    return raw, final


class CaptureGUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("かるた100札 Val 撮影管理")
        self.geometry("1220x900")
        self.minsize(1020, 760)

        self.color_var = tk.StringVar(value="blue20")
        self.kind_var = tk.StringVar(value="2札")
        self.camera_index = tk.IntVar(value=0)
        self._camera_thread = None
        self._stop_camera = threading.Event()
        self._camera_messages = queue.Queue(maxsize=2)
        self._latest_frame = None
        self._live_ref = None
        self._camera_connected = False
        self.status_var = tk.StringVar()
        self.folder_var = tk.StringVar()
        self.selected_index = 1
        self.maps: dict[str, dict[str, dict[int, tuple[int, ...]]]] = {}
        self._photo_ref = None

        self._make_ui()
        self._reload()
        self.bind("<space>", self._space_capture)
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(120, self._poll_camera)
        self.after(1600, self._tick)

    def _make_ui(self):
        style = ttk.Style(self)
        style.configure("Title.TLabel", font=("Yu Gothic UI", 19, "bold"))
        style.configure("Sub.TLabel", font=("Yu Gothic UI", 12))
        outer = ttk.Frame(self, padding=14)
        outer.pack(fill="both", expand=True)

        ttk.Label(outer, text="100札 Val 撮影アシスタント", style="Title.TLabel").pack(anchor="w")
        ttk.Label(outer, text="札番号を記録 → BU160MCFで撮影 → PNG自動保存 → 次の撮影へ",
                  style="Sub.TLabel").pack(anchor="w", pady=(2, 12))

        opts = ttk.Frame(outer)
        opts.pack(fill="x", pady=3)
        ttk.Label(opts, text="色").pack(side="left", padx=(0, 5))
        color_box = ttk.Combobox(opts, textvariable=self.color_var, values=COLORS,
                                 state="readonly", width=13)
        color_box.pack(side="left", padx=(0, 16))
        ttk.Label(opts, text="種類").pack(side="left", padx=(0, 5))
        kind_box = ttk.Combobox(opts, textvariable=self.kind_var, values=KINDS,
                                state="readonly", width=9)
        kind_box.pack(side="left", padx=(0, 16))
        color_box.bind("<<ComboboxSelected>>", lambda _e: self._reload())
        kind_box.bind("<<ComboboxSelected>>", lambda _e: self._reload())
        ttk.Button(opts, text="撮影フォルダを開く", command=self._open_folder).pack(side="left", padx=5)
        ttk.Button(opts, text="現在のフォルダを作成", command=self._make_folder).pack(side="left", padx=5)

        path_frame = ttk.Frame(outer)
        path_frame.pack(fill="x", pady=(4, 10))
        ttk.Label(path_frame, text="保存先：").pack(side="left")
        ttk.Label(path_frame, textvariable=self.folder_var, foreground="#2766a4").pack(side="left")

        camera = ttk.LabelFrame(outer, text="BU160MCF 直接撮影（TeliCamSDK / pytelicam）", padding=9)
        camera.pack(fill="x", pady=(0, 10))
        ttk.Label(camera, text="カメラ番号").pack(side="left", padx=4)
        ttk.Spinbox(camera, textvariable=self.camera_index, from_=0, to=10, width=5).pack(side="left", padx=4)
        ttk.Button(camera, text="カメラ接続", command=self._connect_camera).pack(side="left", padx=5)
        ttk.Button(camera, text="カメラ切断", command=self._disconnect_camera).pack(side="left", padx=5)
        ttk.Label(camera, text="撮影画像は画質を落とさず元解像度のPNGで保存します").pack(side="left", padx=15)

        main = ttk.PanedWindow(outer, orient="horizontal")
        main.pack(fill="both", expand=True)
        left = ttk.Frame(main)
        right = ttk.Frame(main, padding=(13, 3))
        main.add(left, weight=3)
        main.add(right, weight=2)

        columns = ("number", "ids", "filename", "state")
        self.tree = ttk.Treeview(left, columns=columns, show="headings", height=20,
                                 selectmode="browse")
        labels = (("number", "回数", 52), ("ids", "札番号（左から）", 180),
                  ("filename", "保存後ファイル名", 248), ("state", "撮影状況", 78))
        for key, label, width in labels:
            self.tree.heading(key, text=label)
            self.tree.column(key, width=width, minwidth=45,
                             stretch=key in ("ids", "filename"),
                             anchor="center" if key in ("number", "state") else "w")
        self.tree.pack(side="left", fill="both", expand=True)
        scrollbar = ttk.Scrollbar(left, orient="vertical", command=self.tree.yview)
        scrollbar.pack(side="right", fill="y")
        self.tree.configure(yscrollcommand=scrollbar.set)
        self.tree.bind("<<TreeviewSelect>>", self._select)

        ttk.Label(right, text="カメラライブ映像", font=("Yu Gothic UI", 14, "bold")).pack(anchor="w", pady=(4, 3))
        self.live_view = ttk.Label(right, text="「カメラ接続」を押してください", anchor="center", relief="groove")
        self.live_view.pack(fill="x", pady=(0, 5), ipady=90)
        self.capture_button = tk.Button(
            right, text="撮影してPNG保存  （Space）",
            font=("Yu Gothic UI", 18, "bold"), bg="#177a40", fg="white",
            activebackground="#126133", activeforeground="white",
            relief="raised", bd=3, cursor="hand2",
            command=self._capture_photo, height=2,
        )
        self.capture_button.pack(fill="x", pady=(5, 8))
        ttk.Label(right, text="選択した撮影", font=("Yu Gothic UI", 15, "bold")).pack(anchor="w", pady=(7, 6))
        self.current_var = tk.StringVar()
        ttk.Label(right, textvariable=self.current_var, font=("Yu Gothic UI", 13),
                  wraplength=375).pack(anchor="w", pady=(0, 10))

        ttk.Label(right, text="札番号（左→右。例：57 6）").pack(anchor="w")
        self.ids_entry = ttk.Entry(right, font=("Yu Gothic UI", 18))
        self.ids_entry.pack(fill="x", pady=(4, 9))
        self.ids_entry.bind("<Return>", self._enter_capture)
        ttk.Label(right, text="札番号を入力して Enter → CSV記録＋撮影＋次へ",
                  foreground="#19649c").pack(anchor="w", pady=(0, 3))
        ttk.Button(right, text="この行の札番号を保存", command=self._save_row).pack(fill="x", pady=3)
        self.preview = ttk.Label(right, text="画像未撮影", anchor="center", relief="groove")
        self.preview.pack(fill="both", expand=True, pady=7)
        ttk.Button(right, text="この画像を確認してリネーム", command=self._rename_current).pack(fill="x", pady=3)
        self.next_button = tk.Button(
            right, text="次の撮影へ  ▶",
            font=("Yu Gothic UI", 18, "bold"), bg="#195fbd", fg="white",
            activebackground="#10458e", activeforeground="white",
            relief="raised", bd=3, cursor="hand2",
            command=self._next_missing, height=2,
        )
        self.next_button.pack(fill="x", pady=(8, 5))
        ttk.Button(right, text="この色の2札・3札CSVを保存", command=self._save_csv).pack(fill="x", pady=3)
        ttk.Label(right, text="※ 元画像と変更後画像が同時に存在するときは変更しません。",
                  wraplength=375).pack(anchor="w", pady=(7, 0))

        self.progress = ttk.Progressbar(outer, maximum=20)
        self.progress.pack(fill="x", pady=(10, 4))
        ttk.Label(outer, textvariable=self.status_var).pack(anchor="w")

    def _color(self) -> str:
        return self.color_var.get()

    def _kind(self) -> str:
        return self.kind_var.get()

    def _folder(self) -> Path:
        return source_folder(self._color(), self._kind())

    def _load_maps(self, color: str):
        maps = {"2札": {}, "3札": {}}
        file = layout_file(color)
        if file.is_file():
            with file.open(encoding="utf-8-sig", newline="") as stream:
                for row in csv.DictReader(stream):
                    m = re.fullmatch(r"(two|three)_(\d+)\.(png|jpg|jpeg)", row.get("filename", ""), re.I)
                    if not m:
                        continue
                    kind = "2札" if m.group(1).lower() == "two" else "3札"
                    index = int(m.group(2))
                    if not 1 <= index <= 20:
                        continue
                    ids = normalize_ids(row.get("card_ids_left_to_right", ""),
                                        2 if kind == "2札" else 3,
                                        set(card_ids(color)))
                    if ids is not None:
                        maps[kind][index] = ids
        self.maps[color] = maps

    def _reload(self):
        color = self._color()
        if color not in self.maps:
            self._load_maps(color)
        self.selected_index = 1
        self.folder_var.set(str(self._folder()))
        self._refresh()
        self.tree.selection_set("1")
        self.tree.focus("1")
        self._display_selected()

    def _ids_for(self, kind: str, index: int) -> tuple[int, ...]:
        if kind == "単札":
            return (card_ids(self._color())[index - 1],)
        return self.maps[self._color()][kind].get(index, ())

    def _refresh(self):
        kind, color, folder = self._kind(), self._color(), self._folder()
        done = 0
        selected = self.selected_index
        for idx in range(1, DISPLAY_COUNT + 1):
            ids = self._ids_for(kind, idx)
            raw, final = indexed_photos(folder, kind, idx, color)
            if len(final) == 1 and not raw:
                status = "保存済"
                done += 1
            elif raw and not final:
                status = "撮影済"
            elif raw and final or len(final) > 1 or len(raw) > 1:
                status = "要確認"
            else:
                status = "未撮影"
            vals = (str(idx), " / ".join(f"{x:03d}" for x in ids) if ids else "未入力",
                    target_name(kind, idx, color), status)
            if self.tree.exists(str(idx)):
                self.tree.item(str(idx), values=vals)
            else:
                self.tree.insert("", "end", iid=str(idx), values=vals)
        self.progress["value"] = done
        self.status_var.set(f"{color} / {kind}　保存済 {done}/20　｜　撮影中の画像は自動では変更しません")
        self.folder_var.set(str(folder))
        self.selected_index = selected

    def _recorded_current_ids(self) -> bool:
        """Require saved IDs and no unsaved edit before changing shooting row."""
        kind = self._kind()
        if kind == "単札":
            return True  # IDs are fixed by the group's metadata CSV.
        saved = self.maps[self._color()][kind].get(self.selected_index)
        if saved is None:
            return False
        count = 2 if kind == "2札" else 3
        typed = normalize_ids(self.ids_entry.get(), count, set(card_ids(self._color())))
        return typed == saved

    def _allow_move(self) -> bool:
        if self._recorded_current_ids():
            return True
        messagebox.showwarning(
            "札番号が未記録です",
            "次に進む前に、左からの札番号を入力して\n"
            "「この行の札番号を保存」を押してください。\n"
            "入力を変更した場合も保存し直してください。",
        )
        self.ids_entry.focus_set()
        return False

    def _select(self, _event=None):
        selection = self.tree.selection()
        if not selection:
            return
        new_index = int(selection[0])
        if new_index == self.selected_index:
            return
        if not self._allow_move():
            self.tree.selection_set(str(self.selected_index))
            self.tree.focus(str(self.selected_index))
            return
        self.selected_index = new_index
        self._display_selected()
        self.ids_entry.focus_set()

    def _display_selected(self):
        kind, idx, color = self._kind(), self.selected_index, self._color()
        ids = self._ids_for(kind, idx)
        self.current_var.set(f"{color}　{kind}　{idx}/20　　" +
                             ("・".join(f"札{x:03d}" for x in ids) if ids else "札番号未入力"))
        self.ids_entry.delete(0, tk.END)
        self.ids_entry.insert(0, " ".join(str(x) for x in ids))
        raw, final = indexed_photos(self._folder(), kind, idx, color)
        image = final[0] if len(final) == 1 else raw[0] if len(raw) == 1 else None
        self._photo_ref = None
        if image is None:
            self.preview.configure(image="", text="画像未撮影")
            return
        try:
            from PIL import Image, ImageTk
            with Image.open(image) as original:
                original.thumbnail((390, 250))
                pic = ImageTk.PhotoImage(original.copy())
            self._photo_ref = pic
            self.preview.configure(image=pic, text="")
        except ImportError:
            try:
                pic = tk.PhotoImage(file=str(image))
                factor = max(1, (max(pic.width(), pic.height()) + 350 - 1) // 350)
                self._photo_ref = pic.subsample(factor)
                self.preview.configure(image=self._photo_ref, text="")
            except tk.TclError:
                self.preview.configure(image="", text=f"撮影済：{image.name}\n画像プレビューにはPillowが必要です")
        except Exception as exc:
            self.preview.configure(image="", text=f"画像を開けません：{exc}")

    def _save_row(self):
        kind, idx, color = self._kind(), self.selected_index, self._color()
        if kind == "単札":
            messagebox.showinfo("単札", "単札は各色の *_cards.csv に従って札番号が決まっています。")
            return
        ids = normalize_ids(self.ids_entry.get(), 2 if kind == "2札" else 3, set(card_ids(color)))
        if ids is None:
            messagebox.showerror("札番号", "枚数・重複・色が一致しません。選択中の色に属する札番号を左から入力してください。")
            return
        self.maps[color][kind][idx] = ids
        self._save_csv(silent=True)
        self._refresh()
        self._display_selected()

    def _save_csv(self, silent: bool = False):
        color = self._color()
        path = layout_file(color)
        rows = []
        for kind, prefix in (("2札", "two"), ("3札", "three")):
            for idx in range(1, 21):
                ids = self.maps[color][kind].get(idx)
                if ids is None:
                    continue
                rows.append({"filename": f"{prefix}_{idx}.png",
                             "card_ids_left_to_right": ";".join(f"{n:03d}" for n in ids)})
        path.parent.mkdir(parents=True, exist_ok=True)
        # Existing metadata is backed up once before the first edit.
        if path.exists():
            backup = path.with_suffix(".csv.bak")
            if not backup.exists():
                backup.write_bytes(path.read_bytes())
        with path.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=("filename", "card_ids_left_to_right"))
            writer.writeheader()
            writer.writerows(rows)
        if not silent:
            messagebox.showinfo("CSV保存", f"{len(rows)}行を保存しました。\n{path}")

    def _rename_current(self):
        kind, index, color = self._kind(), self.selected_index, self._color()
        if kind != "単札" and not self._ids_for(kind, index):
            messagebox.showerror("札番号", "この撮影の札番号を入力・保存してからリネームしてください。")
            return
        folder = self._folder()
        raw, final = indexed_photos(folder, kind, index, color)
        if len(final) == 1 and not raw:
            messagebox.showinfo("保存済", "すでにリネーム済みです。")
            return
        if len(raw) != 1 or final:
            messagebox.showwarning("確認が必要", f"対象の karuta_{index} が1件だけ存在し、保存先が未使用である必要があります。\n元画像={len(raw)}件　保存先={len(final)}件")
            return
        src = raw[0]
        dest = src.with_name(target_name(kind, index, color, src.suffix.lower()))
        if dest.exists():
            messagebox.showerror("上書き防止", f"保存先が既にあります：\n{dest}")
            return
        if not messagebox.askyesno("リネーム確認", f"{src.name}\n↓\n{dest.name}\n\n画像の札番号・向きを確認しましたか？"):
            return
        try:
            src.rename(dest)
        except OSError as exc:
            messagebox.showerror("リネーム失敗", str(exc))
            return
        self._refresh()
        self._display_selected()

    def _next_missing(self):
        if not self._allow_move():
            return
        kind, color, folder = self._kind(), self._color(), self._folder()
        for offset in range(1, 21):
            idx = (self.selected_index - 1 + offset) % 20 + 1
            raw, final = indexed_photos(folder, kind, idx, color)
            if not raw and not final:
                self.tree.selection_set(str(idx))
                self.tree.see(str(idx))
                self._select()
                return
        messagebox.showinfo("完了", "未撮影の行はありません。")

    def _make_folder(self):
        folder = self._folder()
        if messagebox.askyesno("フォルダ作成", f"撮影先フォルダを作成しますか？\n{folder}"):
            folder.mkdir(parents=True, exist_ok=True)
            self._refresh()

    def _open_folder(self):
        folder = self._folder()
        if not folder.is_dir():
            messagebox.showerror("フォルダがありません", f"先に「現在のフォルダを作成」を押してください。\n{folder}")
            return
        try:
            if sys.platform == "win32":
                os.startfile(str(folder))
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(folder)])
            else:
                subprocess.Popen(["xdg-open", str(folder)])
        except OSError as exc:
            messagebox.showerror("起動できません", str(exc))

    def _connect_camera(self):
        if self._camera_thread is not None and self._camera_thread.is_alive():
            messagebox.showinfo("カメラ", "カメラは接続中です。")
            return
        self._stop_camera.clear()
        self._camera_connected = False
        self._latest_frame = None
        index = self.camera_index.get()

        def run_camera():
            camera = None
            try:
                camera = TeliCamera(index)
                self._camera_messages.put(("connected", None))
                while not self._stop_camera.is_set():
                    frame = camera.read()
                    try:
                        self._camera_messages.put_nowait(("frame", frame))
                    except queue.Full:
                        # Discard a stale preview to prioritize a newer one.
                        try:
                            self._camera_messages.get_nowait()
                        except queue.Empty:
                            pass
                        try:
                            self._camera_messages.put_nowait(("frame", frame))
                        except queue.Full:
                            pass
            except Exception as exc:
                try:
                    self._camera_messages.put_nowait(("error", str(exc)))
                except queue.Full:
                    pass
            finally:
                if camera is not None:
                    camera.close()
                try:
                    self._camera_messages.put_nowait(("closed", None))
                except queue.Full:
                    pass

        self._camera_thread = threading.Thread(target=run_camera, name="TeliValCapture", daemon=True)
        self._camera_thread.start()
        self.status_var.set("BU160MCFに接続しています...")

    def _disconnect_camera(self):
        self._stop_camera.set()
        self._camera_connected = False
        self._latest_frame = None
        self.live_view.configure(image="", text="カメラ切断中")
        self._live_ref = None

    def _poll_camera(self):
        newest = None
        try:
            while True:
                event, payload = self._camera_messages.get_nowait()
                if event == "frame":
                    newest = payload
                elif event == "connected":
                    self._camera_connected = True
                elif event == "error":
                    self._camera_connected = False
                    self.status_var.set("カメラエラー: " + payload)
                    self.live_view.configure(image="", text="接続失敗：\n" + payload)
                elif event == "closed":
                    self._camera_connected = False
        except queue.Empty:
            pass
        if newest is not None and not self._stop_camera.is_set():
            self._latest_frame = newest
            try:
                # Preview is resized; original BGR frame is kept unchanged for saving.
                h, w = newest.shape[:2]
                scale = min(390 / w, 250 / h, 1.0)
                preview = cv2.resize(newest, (max(1, int(w*scale)), max(1, int(h*scale))),
                                     interpolation=cv2.INTER_AREA)
                # Crosshair is PREVIEW ONLY. Keep newest camera frame untouched
                # in self._latest_frame for full-resolution saved PNG images.
                vh, vw = preview.shape[:2]
                cx, cy = vw // 2, vh // 2
                cv2.line(preview, (cx, 0), (cx, vh - 1), (0, 0, 0), 3, cv2.LINE_AA)
                cv2.line(preview, (0, cy), (vw - 1, cy), (0, 0, 0), 3, cv2.LINE_AA)
                cv2.line(preview, (cx, 0), (cx, vh - 1), (0, 230, 255), 1, cv2.LINE_AA)
                cv2.line(preview, (0, cy), (vw - 1, cy), (0, 230, 255), 1, cv2.LINE_AA)
                ok, encoded = cv2.imencode(".png", preview)
                if ok:
                    photo = tk.PhotoImage(data=base64.b64encode(encoded).decode("ascii"))
                    self._live_ref = photo
                    self.live_view.configure(image=photo, text="")
            except Exception as exc:
                self.status_var.set("プレビュー更新エラー: " + str(exc))
        if self.winfo_exists():
            self.after(120, self._poll_camera)

    def _enter_capture(self, event):
        """Enter in the card-number field: validate/record and take one photo."""
        if self._kind() != "単札":
            count = 2 if self._kind() == "2札" else 3
            ids = normalize_ids(self.ids_entry.get(), count, set(card_ids(self._color())))
            if ids is None:
                messagebox.showwarning(
                    "札番号を確認してください",
                    f"{count}枚の札番号を左から入力してください。"
                    "同じ色の異なる札を指定する必要があります。",
                )
                self.ids_entry.focus_set()
                return "break"
        self._capture_photo()
        return "break"

    def _space_capture(self, event):
        # Do not accidentally capture while entering card IDs.
        if isinstance(self.focus_get(), (ttk.Entry, tk.Entry, ttk.Spinbox)):
            return
        self._capture_photo()

    def _capture_photo(self):
        frame = self._latest_frame
        if not self._camera_connected or frame is None:
            messagebox.showwarning("カメラ", "カメラを接続し、ライブ映像が表示されてから撮影してください。")
            self.ids_entry.focus_set()
            return
        kind, index, color = self._kind(), self.selected_index, self._color()
        if kind != "単札":
            # Persist edited card IDs before shooting. Do not silently use stale IDs.
            count = 2 if kind == "2札" else 3
            ids = normalize_ids(self.ids_entry.get(), count, set(card_ids(color)))
            if ids is None:
                messagebox.showerror("札番号", f"{count}札の番号を左から正確に入力してください。")
                return
            self.maps[color][kind][index] = ids
            self._save_csv(silent=True)
        folder = self._folder()
        filename = target_name(kind, index, color, ".png")
        target = folder / filename
        raw, final = indexed_photos(folder, kind, index, color)
        if raw or final or target.exists():
            messagebox.showwarning("上書き防止", f"同じ撮影番号の画像が既にあります。\n{folder}\n手動で内容を確認してください。")
            return
        try:
            folder.mkdir(parents=True, exist_ok=True)
            ok, encoded = cv2.imencode(".png", frame)
            if not ok:
                raise RuntimeError("PNG形式のエンコードに失敗しました")
            # Exclusive create prevents accidental overwriting of Val originals.
            with target.open("xb") as f:
                f.write(encoded.tobytes())
        except Exception as exc:
            messagebox.showerror("保存失敗", str(exc))
            return
        self._refresh()
        self._display_selected()
        self._next_missing()
        self.ids_entry.focus_set()
        self.ids_entry.selection_range(0, tk.END)

    def _on_close(self):
        self._disconnect_camera()
        self.destroy()

    def _tick(self):
        try:
            self._refresh()
            # Preserve editing text, refresh only the thumbnail on row changes.
            kind, idx, color = self._kind(), self.selected_index, self._color()
            raw, final = indexed_photos(self._folder(), kind, idx, color)
            observed = (str(final[0]) if len(final) == 1 else str(raw[0]) if len(raw) == 1 else "")
            if observed != getattr(self, "_shown_image", ""):
                self._shown_image = observed
                self._display_selected()
        except (OSError, ValueError) as exc:
            self.status_var.set(f"確認エラー: {exc}")
        self.after(1600, self._tick)


if __name__ == "__main__":
    CaptureGUI().mainloop()

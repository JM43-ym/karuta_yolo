"""Reopen saved YOLO review results in a read-only Tkinter dashboard.

Read error_review.csv directly, so changes in CSV are reflected when refreshed.
Supports both 20-class and 100-class predictions, including 100-class nested images.
No modifications to existing review results.
"""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox


def rows_from_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def split_tokens(value):
    return [part.strip() for part in str(value or "").replace("，", ",").replace("、", ",").split(",") if part.strip()]


def pairs_from_text(value):
    pairs = []
    for part in split_tokens(value):
        cells = part.replace("→", ">").replace("->", ">").split(">")
        if len(cells) == 2 and all(p.strip().isdigit() for p in cells):
            pairs.append(tuple(f"{int(v):03d}" for v in cells))
    return pairs


def summarize(folder):
    entries = rows_from_csv(folder / "error_review.csv")
    missed = Counter()
    wrong = Counter()
    positions = Counter()
    total = Counter()
    for row in entries:
        for name in ("predictions", "actual_cards", "correct", "misclassified_count",
                     "missed_count", "false_positives"):
            total[name] += int(row.get(name) or 0)
        missed.update(f"{int(card):03d}" for card in split_tokens(row.get("missed_cards", "")) if card.isdigit())
        wrong.update(pairs_from_text(row.get("misclassifications", "")))
        positions.update(split_tokens(row.get("missed_positions", "")))
    return entries, total, missed, wrong, positions


class SummaryWindow:
    def __init__(self, parent, master, groups, base=None):
        self.master = master
        self.groups = groups
        self.window = tk.Toplevel(parent)
        self.window.title("保存済み集計｜20／100クラス 誤分類・未検出")
        self.window.geometry("1460x910")
        self.window.minsize(980, 650)
        self.base = Path(base) if base else None
        self.paths = {}
        self.current = None
        self.mode = tk.StringVar(value="auto")
        self.display_mode = tk.StringVar(value="誤分類ありのみ")
        top = ttk.Frame(self.window, padding=10)
        top.pack(fill="x")
        ttk.Button(top, text="保存済みフォルダを開く", command=self.choose).pack(side="left")
        ttk.Label(top, text="集計対象").pack(side="left", padx=(12, 4))
        self.selection = ttk.Combobox(top, state="readonly", width=65)
        self.selection.pack(side="left", fill="x", expand=True)
        self.selection.bind("<<ComboboxSelected>>", lambda _e: self.display())
        ttk.Button(top, text="再読み込み", command=self.display).pack(side="left", padx=8)
        self.status = ttk.Label(self.window, text="保存済み error_review.csv を選択してください", padding=(12, 4))
        self.status.pack(fill="x")
        self.metrics = ttk.Frame(self.window, padding=(10, 5))
        self.metrics.pack(fill="x")
        self.metric_widgets = []
        for title in ("レビュー済み画像", "正解", "誤分類", "未検出", "余分な検出"):
            card = ttk.LabelFrame(self.metrics, text=title, padding=9)
            card.pack(side="left", fill="x", expand=True, padx=4)
            lbl = ttk.Label(card, text="—", font=("Yu Gothic", 20, "bold"))
            lbl.pack()
            self.metric_widgets.append(lbl)

        main = ttk.Panedwindow(self.window, orient="horizontal")
        main.pack(fill="both", expand=True, padx=10, pady=6)
        left = ttk.Frame(main)
        right = ttk.Frame(main)
        main.add(left, weight=4)
        main.add(right, weight=6)

        ttk.Label(left, text="未検出位置（画像上側 ↑）", font=("Yu Gothic", 12, "bold")).pack(anchor="w")
        board = ttk.Frame(left, padding=5)
        board.pack(fill="x")
        self.board = []
        for r in range(5):
            line=[]
            for c in range(4):
                label=tk.Label(board, text="0", bg="#E6F6EA", fg="#183D31",
                               font=("Yu Gothic", 15, "bold"), relief="solid", bd=1, height=2)
                label.grid(row=r, column=c, sticky="nsew", padx=3, pady=3)
                line.append(label)
            self.board.append(line)
        for c in range(4):
            board.grid_columnconfigure(c, weight=1)

        ttk.Label(left, text="未検出札｜番号・決まり字・回数", font=("Yu Gothic", 12, "bold")).pack(anchor="w", pady=(8, 2))
        self.missed_table = self._table(left, ("札番号", "決まり字", "色", "回数"), 10)
        ttk.Label(left, text="保存済みレビュー画像", font=("Yu Gothic", 12, "bold")).pack(anchor="w", pady=(8, 2))
        self.image_table = self._table(left, ("画像", "正解", "誤分類", "未検出"), 7)
        
        controls = ttk.Frame(right)
        controls.pack(fill="x")
        ttk.Label(controls, text="誤分類マトリクス｜正解札 × 予測札",
                  font=("Yu Gothic", 12, "bold")).pack(side="left")
        ttk.Combobox(controls, state="readonly", width=18,
                     textvariable=self.display_mode, values=("誤分類ありのみ", "全クラス")).pack(side="right")
        self.display_mode.trace_add("write", lambda *_: self.draw_matrix())
        self.matrix_container = ttk.Frame(right)
        self.matrix_container.pack(fill="both", expand=True, pady=(6, 2))
        self.matrix = self._table(self.matrix_container, ("正解＼予測",), 19, horizontally=True)
        self.summary = ttk.Label(right, text="正解札を行、予測札を列で表示します。", wraplength=620)
        self.summary.pack(anchor="w", pady=6)
        if self.base:
            self.load_base(self.base)

    def _table(self, parent, columns, height, horizontally=False):
        frame=ttk.Frame(parent)
        frame.pack(fill="both", expand=True)
        tree=ttk.Treeview(frame, columns=columns, show="headings", height=height)
        for name in columns:
            tree.heading(name, text=name)
            tree.column(name, width=125 if name=="画像" else 85, anchor="center", stretch=False)
        y=ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
        y.pack(side="right", fill="y")
        tree.configure(yscrollcommand=y.set)
        if horizontally:
            x=ttk.Scrollbar(frame, orient="horizontal", command=tree.xview)
            x.pack(side="bottom", fill="x")
            tree.configure(xscrollcommand=x.set)
        tree.pack(side="left", fill="both", expand=True)
        return tree

    def choose(self):
        folder=filedialog.askdirectory(parent=self.window, initialdir=str(self.base or Path.cwd()),
                                       title="error_review.csvを保存したフォルダか、その親フォルダを選択")
        if folder:
            self.load_base(Path(folder))

    def load_base(self, base):
        base=Path(base)
        files=sorted(base.rglob("error_review.csv"))
        if (base/"error_review.csv").is_file() and base/"error_review.csv" not in files:
            files.insert(0,base/"error_review.csv")
        if not files:
            messagebox.showwarning("集計なし", "選択フォルダの下に error_review.csv がありません。", parent=self.window)
            return
        self.base=base
        self.paths={}
        for f in files:
            name=f.parent.relative_to(base).as_posix()
            self.paths[name]=f.parent
        self.selection["values"]=list(self.paths)
        self.selection.current(0)
        self.display()

    def detected_mode(self, folder):
        value=str(folder).lower().replace("\\", "/")
        if "karuta100_labeled" in value or "karuta100" in value:
            return "100"
        for color in self.groups:
            if color+"20" in value:
                return color+"20"
        return "100"

    def display(self):
        key=self.selection.get()
        if key not in self.paths:
            return
        folder=self.paths[key]
        try:
            self.entries,self.totals,self.misses,self.wrong,self.positions=summarize(folder)
        except (OSError,ValueError,KeyError) as exc:
            messagebox.showerror("読み込み失敗", str(exc), parent=self.window)
            return
        self.current=folder
        total_images=None
        sum_file=folder/"error_summary.csv"
        if sum_file.is_file():
            try:
                values=rows_from_csv(sum_file)
                total_images=int(values[0].get("total_images") or values[0].get("all_images") or 0) if values else None
            except (OSError,ValueError,IndexError):
                pass
        self.status.configure(text=f"読み込み: {folder}　　レビュー済み {len(self.entries)} / "
                                   f"{total_images if total_images is not None else '?'} 画像　　（閲覧専用）")
        for widget,number in zip(self.metric_widgets, (len(self.entries),
             self.totals["correct"], self.totals["misclassified_count"],
             self.totals["missed_count"], self.totals["false_positives"])):
            widget.configure(text=str(number))
        max_count=max(self.positions.values(),default=0)
        for r in range(5):
            for c in range(4):
                count=self.positions[f"{r+1}-{c+1}"]
                intensity=count/max_count if max_count else 0
                bg=("#E6F6EA" if count==0 else
                    "#B1E0CC" if intensity<.35 else
                    "#6BC9A4" if intensity<.7 else "#15946A")
                self.board[r][c].configure(text=str(count),bg=bg,fg="white" if intensity>=.7 else "#183D31")
        self._clear(self.missed_table)
        for card in sorted(self.misses, key=lambda v:(-self.misses[v],int(v))):
            data=self.master.get(card)
            if not data:continue
            self.missed_table.insert("", "end", values=(
                card,data["kimariji"],data["color"],self.misses[card]))
        self._clear(self.image_table)
        for row in self.entries:
            self.image_table.insert("", "end", values=(
                row.get("image",""),row.get("correct",0),
                row.get("misclassified_count",0),row.get("missed_count",0)))
        self.draw_matrix()

    @staticmethod
    def _clear(tree):
        for item in tree.get_children():
            tree.delete(item)

    def draw_matrix(self):
        if self.current is None:
            return
        mode=self.detected_mode(self.current)
        all_ids=(sorted(self.master, key=int) if mode=="100" else self.groups[mode[:-2]])
        if self.display_mode.get()=="誤分類ありのみ":
            ids=sorted({x for pair in self.wrong for x in pair}, key=int)
        else:
            ids=all_ids
        if not ids:
            ids=[]
        columns=["正解＼予測"]+[f"{i} {self.master[i]['kimariji']}" for i in ids]
        tree=self.matrix
        self._clear(tree)
        tree["columns"]=columns
        for i,col in enumerate(columns):
            tree.heading(col,text=col)
            tree.column(col,anchor="center",width=116 if i==0 else 82,stretch=False)
        for a in ids:
            tree.insert("", "end",values=[
                f"{a} {self.master[a]['kimariji']}",
                *[self.wrong[(a,b)] if self.wrong[(a,b)] else "" for b in ids]
            ])
        self.summary.configure(text=(
            f"対象: {mode}クラス ／ 誤分類 {sum(self.wrong.values())} 件。"
            " 色をまたぐ誤分類も全クラス表示で確認できます。"
            " 『誤分類ありのみ』では発生した札番号だけを表示します。"
            if ids else "誤分類0件です。『全クラス』で札一覧を表示できます。"
        ))


def open_summary(parent, master, groups, base=None):
    return SummaryWindow(parent, master, groups, base)

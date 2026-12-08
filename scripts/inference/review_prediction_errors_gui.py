"""Interactive review of YOLO errors, with automatic filenames and save paths.

Choose a folder under runs/green20_labeled or runs/karuta100_labeled. It may contain many nested
prediction folders. Every folder holding predictions.csv and *_pred.png is
discovered automatically. Review results are saved alongside predictions.csv.

For each image enter:
- misclassifications as 'correct>predicted', separated by commas (repeat for multiplicity)
- missed card numbers separated by commas (one per genuinely undetected card)
- false-positive count (predictions corresponding to NO physical card)
Do not count a misclassified card as both misclassification and miss.

Run:
    uv run --no-sync python scripts/inference/review_prediction_errors_gui.py
"""
from __future__ import annotations
import csv
from collections import Counter
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT/"runs/karuta100_labeled" if (ROOT/"runs/karuta100_labeled").is_dir() else ROOT/"runs/green20_labeled"
REVIEW_FILE = "error_review.csv"
SUMMARY_FILE = "error_summary.csv"


def nonempty_tokens(value: str):
    return [x.strip() for x in value.replace("，", ",").replace("、", ",").split(",") if x.strip()]


def card_id(token: str):
    token = token.strip()
    if not token.isdigit() or not 1 <= int(token) <= 100:
        raise ValueError(f"札番号は1〜100の整数で入力してください: {token!r}")
    return f"{int(token):03d}"


def parsed_misclasses(text):
    result = []
    for part in nonempty_tokens(text):
        pair = part.replace("→", ">").replace("->", ">").split(">")
        if len(pair) != 2:
            raise ValueError("誤分類は 38>23, 8>9 の形式で入力してください")
        result.append((card_id(pair[0]),card_id(pair[1])))
    return result


def load_predictions(csvfile):
    counts=Counter()
    with csvfile.open(encoding="utf-8-sig",newline="") as f:
        for row in csv.DictReader(f):
            counts[row["image"]]+=1
    return counts


def load_existing(folder):
    path=folder/REVIEW_FILE
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8-sig",newline="") as f:
        return {row["image"]:row for row in csv.DictReader(f)}


class ReviewApp:
    def __init__(self,root):
        self.root=root
        root.title("競技かるた YOLO：誤分類・未検出レビュー")
        root.geometry("1180x820")
        self.records=[]
        self.current=0
        self.photo=None
        self.review={}
        self.group_counts={}
        self.group_names={}
        bar=ttk.Frame(root,padding=10)
        bar.pack(fill="x")
        ttk.Button(bar,text="推論フォルダを選択",command=self.select_folder).pack(side="left")
        self.path_label=ttk.Label(bar,text="フォルダ未選択",wraplength=900)
        self.path_label.pack(side="left",padx=15)

        frame=ttk.Frame(root,padding=10)
        frame.pack(fill="both",expand=True)
        self.canvas=ttk.Label(frame,anchor="center")
        self.canvas.pack(side="left",fill="both",expand=True)
        right=ttk.Frame(frame,width=380,padding=10)
        right.pack(side="right",fill="y")
        self.name=ttk.Label(right,text="",wraplength=360,font=("Yu Gothic",13,"bold"))
        self.name.pack(fill="x",pady=9)
        self.info=ttk.Label(right,text="",wraplength=360)
        self.info.pack(fill="x",pady=8)
        ttk.Label(right,text="誤分類（正解>予測、カンマ区切り）").pack(anchor="w")
        self.mis=tk.StringVar()
        ttk.Entry(right,textvariable=self.mis,width=42).pack(fill="x",pady=5)
        ttk.Label(right,text="未検出の札番号（カンマ区切り）").pack(anchor="w")
        self.missed=tk.StringVar()
        ttk.Entry(right,textvariable=self.missed,width=42).pack(fill="x",pady=5)
        ttk.Label(right,text="未検出位置（1-3,2-4など。上から行・左から列）").pack(anchor="w")
        self.missed_positions=tk.StringVar()
        ttk.Entry(right,textvariable=self.missed_positions,width=42).pack(fill="x",pady=5)
        ttk.Label(right,text="余分な検出（背景など）件数").pack(anchor="w")
        self.fp=tk.StringVar(value="0")
        ttk.Entry(right,textvariable=self.fp,width=42).pack(fill="x",pady=5)
        ttk.Label(right,text="撮影されている実際の札枚数").pack(anchor="w")
        self.actual=tk.StringVar(value="20")
        ttk.Entry(right,textvariable=self.actual,width=42).pack(fill="x",pady=5)
        ttk.Label(right,text="メモ（任意）").pack(anchor="w")
        self.memo=tk.StringVar()
        ttk.Entry(right,textvariable=self.memo,width=42).pack(fill="x",pady=5)
        self.status=ttk.Label(right,text="フォルダ選択後、画像ごとに入力",wraplength=340)
        self.status.pack(fill="x",pady=16)
        nav=ttk.Frame(right)
        nav.pack(fill="x",pady=12)
        ttk.Button(nav,text="← 前の画像",command=lambda:self.move(-1)).pack(side="left")
        ttk.Button(nav,text="次の画像 →",command=lambda:self.move(+1)).pack(side="right")
        ttk.Button(right,text="この画像を保存",command=self.save_current).pack(fill="x",pady=5)
        ttk.Button(right,text="全フォルダの集計CSVを出力",command=self.save_all).pack(fill="x",pady=5)
        ttk.Label(right,text="誤分類した札は未検出にも入力しないでください。\n画像名・検出数は predictions.csv から自動取得します。",
                  wraplength=350,foreground="#586475").pack(anchor="w",pady=12)
        self.base=None

    def select_folder(self):
        selected=filedialog.askdirectory(initialdir=str(DEFAULT if DEFAULT.exists() else ROOT))
        if not selected:return
        folder=Path(selected)
        paths=sorted(folder.rglob("predictions.csv"))
        if (folder/"predictions.csv").is_file() and (folder/"predictions.csv") not in paths:
            paths.insert(0,folder/"predictions.csv")
        if not paths:
            messagebox.showerror("エラー","選択したフォルダ以下に predictions.csv が見つかりません")
            return
        records=[];review={};groups={};names={}
        for csvpath in paths:
            group=csvpath.parent
            counts=load_predictions(csvpath)
            # 100-class inference writes images into a nested images/ folder; legacy green20 writes beside predictions.csv.
            images=sorted(group.glob("*_pred.png"))
            if not images:
                images=sorted((group/"images").glob("*_pred.png"))
            if not images:continue
            groups[group]=counts
            names[group]=group.relative_to(folder).as_posix() if group!=folder else "."
            review[group]=load_existing(group)
            for p in images:
                original_name=p.name[:-len("_pred.png")]+".png"
                records.append((group,p,original_name,counts.get(original_name,0)))
        if not records:
            messagebox.showerror("エラー","予測画像 (*_pred.png) が見つかりません")
            return
        self.base=folder;self.records=records;self.review=review
        self.group_counts=groups;self.group_names=names
        self.current=0
        self.path_label.config(text=str(folder))
        self.show_current()

    def show_current(self):
        if not self.records:return
        group,p,name,num=self.records[self.current]
        self.name.config(text=f"{self.current+1}/{len(self.records)}  {p.name}")
        self.info.config(text=f"推論フォルダ：{group}\n検出数（CSV）：{num}")
        existing=self.review[group].get(name,{})
        self.mis.set(existing.get("misclassifications",""))
        self.missed.set(existing.get("missed_cards",""))
        self.missed_positions.set(existing.get("missed_positions",""))
        self.fp.set(existing.get("false_positives","0"))
        self.actual.set(existing.get("actual_cards","20"))
        self.memo.set(existing.get("memo",""))
        image=Image.open(p).convert("RGB")
        image.thumbnail((750,680))
        self.photo=ImageTk.PhotoImage(image)
        self.canvas.config(image=self.photo)
        self.status.config(text="入力済み" if existing else "未入力")

    def collect(self):
        group,path,name,detections=self.records[self.current]
        pairs=parsed_misclasses(self.mis.get())
        missed=[card_id(x) for x in nonempty_tokens(self.missed.get())]
        positions=nonempty_tokens(self.missed_positions.get())
        for item in positions:
            pair=item.replace("ー","-").split("-")
            if len(pair)!=2 or not all(q.isdigit() for q in pair) or not (1 <= int(pair[0]) <= 5 and 1 <= int(pair[1]) <= 4):
                raise ValueError("位置は 1-3,2-4 の形式で5行4列を入力してください")
        if positions and len(positions)!=len(missed):
            raise ValueError("未検出の位置を入力する場合は未検出札と同じ件数にしてください")
        fp=int(self.fp.get())
        actual=int(self.actual.get())
        if fp<0 or actual<0:raise ValueError("件数に負数は指定できません")
        if len(pairs)+fp>detections:
            raise ValueError(f"誤分類{len(pairs)}＋余分な検出{fp}が予測数{detections}を超えています")
        correct=detections-len(pairs)-fp
        found=correct+len(pairs)
        computed=found+len(missed)
        if computed!=actual:
            ok=messagebox.askyesno("件数確認",
                f"検出数{detections}、誤分類{len(pairs)}、未検出{len(missed)}、"
                f"余分な検出{fp}から求めた実際の札数は{computed}です。\n"
                f"入力した実際の札枚数は{actual}です。\nこのまま保存しますか？")
            if not ok:return None
        return {"image":name,"predictions":detections,"actual_cards":actual,
                "correct":correct,"misclassified_count":len(pairs),
                "missed_count":len(missed),"false_positives":fp,
                "misclassifications":",".join(a+">"+b for a,b in pairs),
                "missed_cards":",".join(missed),
                "missed_positions":",".join(positions),"memo":self.memo.get()}

    def save_current(self):
        if not self.records:return False
        try:entry=self.collect()
        except ValueError as ex:
            messagebox.showerror("入力エラー",str(ex));return False
        if entry is None:return False
        group=self.records[self.current][0]
        self.review[group][entry["image"]]=entry
        self.write_group(group)
        self.status.config(text="保存済み")
        return True

    def write_group(self,group):
        vals=list(self.review[group].values())
        fields=["image","predictions","actual_cards","correct","misclassified_count",
                "missed_count","false_positives","misclassifications","missed_cards","missed_positions","memo"]
        with (group/REVIEW_FILE).open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore")
            w.writeheader();w.writerows(sorted(vals,key=lambda x:x["image"]))
        totals={k:sum(int(row.get(k,0)) for row in vals)
                for k in ("predictions","actual_cards","correct","misclassified_count",
                          "missed_count","false_positives")}
        summary={"prediction_folder":str(group),"reviewed_images":len(vals),
                 "all_images":sum(1 for r in self.records if r[0]==group),**totals}
        with (group/SUMMARY_FILE).open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(summary))
            w.writeheader();w.writerow(summary)
        by_pair=Counter()
        by_missed=Counter()
        for r in vals:
            for pair in parsed_misclasses(r.get("misclassifications","")):
                by_pair[pair]+=1
            for c in nonempty_tokens(r.get("missed_cards","")):
                by_missed[card_id(c)]+=1
        with (group/"misclassification_matrix.csv").open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.writer(f);w.writerow(["true_card","predicted_card","count"])
            for (a,b),count in sorted(by_pair.items()):w.writerow([a,b,count])
        by_position=Counter()
        for r in vals:
            for item in nonempty_tokens(r.get("missed_positions","")):
                by_position[item]+=1
        with (group/"missed_positions_count.csv").open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.writer(f);w.writerow(["row","column","count"])
            for pos,count in sorted(by_position.items()):
                row,col=pos.split("-")
                w.writerow([row,col,count])
        with (group/"missed_cards_count.csv").open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.writer(f);w.writerow(["card_id","count"])
            for c,count in sorted(by_missed.items()):w.writerow([c,count])

    def move(self,delta):
        if not self.records:return
        if not self.save_current():return
        self.current=(self.current+delta)%len(self.records)
        self.show_current()

    def save_all(self):
        if not self.records:return
        if not self.save_current():return
        summary=[]
        for group in self.review:
            self.write_group(group)
            summary.append({
                "relative_prediction_folder":self.group_names[group],
                "reviewed_images":len(self.review[group]),
                "total_images":sum(1 for r in self.records if r[0]==group),
                **{key:sum(int(r.get(key,0)) for r in self.review[group].values())
                   for key in ("correct","misclassified_count","missed_count","false_positives")}
            })
        dest=self.base/"error_review_all_folders.csv"
        with dest.open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(summary[0]))
            w.writeheader();w.writerows(summary)
        messagebox.showinfo("保存完了",
            f"各推論フォルダに集計CSVを保存しました。\n全体一覧：{dest}")


def main():
    root=tk.Tk()
    ReviewApp(root)
    root.mainloop()


if __name__=="__main__":
    main()

"""Shared 20-/100-class YOLO prediction review GUI.

- Compatible with green20 *_pred.png beside predictions.csv and karuta100 images/*_pred.png.
- Review 5x4 real-card board: select missing card, then click its board position.
- Card-number / kimariji selection for missed and misclassified cards.
- Existing error_review.csv files are loaded and preserved.
- Writes CSV per prediction folder and Excel reports when artifact_tool is available.
- Never alters YOLO training/inference images or original predictions.csv.

Run: uv run --no-sync python scripts/inference/review_prediction_errors_gui.py
"""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk, simpledialog
from PIL import Image, ImageTk

ROOT=Path(__file__).resolve().parents[2]
DEFAULT=ROOT/"runs/karuta100_labeled" if (ROOT/"runs/karuta100_labeled").exists() else ROOT/"runs/green20_labeled"
REVIEW_FILE="error_review.csv"

COLORS={"green":"緑","blue":"青","pink":"桃","yellow":"黄","orange":"橙"}
FIELDS=["image","predictions","actual_cards","correct","misclassified_count","missed_count",
        "false_positives","misclassifications","missed_cards","missed_positions","memo"]
PRETTY=["正解札番号","正解決まり字","予測札番号","予測決まり字","回数"]


def tokens(value):
    return [v.strip() for v in str(value or "").replace("，",",").replace("、",",").split(",") if v.strip()]


def cid(raw):
    s=str(raw).strip()
    if not s.isdigit() or not 1<=int(s)<=100:
        raise ValueError(f"札番号は1～100を入力してください: {raw}")
    return f"{int(s):03d}"


def parse_pairs(value):
    result=[]
    for item in tokens(value):
        p=item.replace("→",">").replace("->",">").split(">")
        if len(p)!=2:raise ValueError(f"誤分類は 008>009 の形式: {item}")
        result.append((cid(p[0]),cid(p[1])))
    return result


def card_master():
    result={}
    groups={}
    for color in COLORS:
        with (ROOT/"data/metadata"/f"{color}20_cards.csv").open(encoding="utf-8-sig",newline="") as f:
            entries=list(csv.DictReader(f))
        if len(entries)!=20:raise ValueError(f"{color}20: 20札のCSVが必要です")
        groups[color]=[]
        for n,r in enumerate(entries):
            card=cid(r["card_id"])
            if card in result:raise ValueError(f"札番号重複: {card}")
            result[card]={"kimariji":r["decision_prefix"],"color":color,"local":n}
            groups[color].append(card)
    if len(result)!=100:raise ValueError("マスタCSVに100札がそろっていません")
    return result,groups


def card_label(card,master):
    x=master[card]
    return f"{card}  {x['kimariji']}（{COLORS[x['color']]}）"


def load_review(group):
    f=group/REVIEW_FILE
    if not f.is_file():return {}
    with f.open(encoding="utf-8-sig",newline="") as h:
        return {r["image"]:r for r in csv.DictReader(h)}


def write_csv(path,rows,fields):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore")
        w.writeheader();w.writerows(rows)


def save_xlsx(path, tables):
    """Optional Excel export with artifact_tool; CSV remains available regardless."""
    try:
        from artifact_tool import Workbook, SpreadsheetFile
    except ImportError:
        return "artifact_tool がないためExcel出力は省略しました（CSVは保存済み）"
    try:
        wb=Workbook.create()
        for name,(headers,records) in tables.items():
            ws=wb.worksheets.add(name[:31])
            body=[list(headers)]+[list(row) for row in records]
            if not body[0]:continue
            ws.get_range_by_indexes(0,0,len(body),len(headers)).values=body
            ws.get_range_by_indexes(0,0,1,len(headers)).format={
                "fill":"#194B92","font":{"bold":True,"color":"#FFFFFF"},
                "row_height":26,"wrap_text":True,
            }
            ws.freeze_panes.freeze_rows(1)
            ws.get_range_by_indexes(0,0,len(body),len(headers)).format.column_width=18
        SpreadsheetFile.export_xlsx(wb).save(str(path))
        return ""
    except Exception as exc:
        return f"Excel出力に失敗: {exc}（CSVは保存済み）"


class ReviewApp:
    def __init__(self,root):
        self.root=root
        self.master,self.groups=card_master()
        self.records=[];self.review={};self.idx=0;self.picture=None;self.base=None
        self.group_mode={};self.group_names={}
        root.title("競技かるた｜誤分類・未検出レビュー（20／100クラス共通）")
        root.geometry("1500x920")
        outer=ttk.Frame(root,padding=8);outer.pack(fill="both",expand=True)
        top=ttk.Frame(outer);top.pack(fill="x")
        ttk.Button(top,text="推論フォルダを選択",command=self.choose_folder).pack(side="left")
        self.path=ttk.Label(top,text="フォルダ未選択");self.path.pack(side="left",padx=12)
        self.mode_var=tk.StringVar(value="auto")
        ttk.Label(top,text="対象:").pack(side="right")
        self.mode_box=ttk.Combobox(top,textvariable=self.mode_var,values=("auto","100","green20","blue20","pink20","yellow20","orange20"),state="readonly",width=12)
        self.mode_box.pack(side="right",padx=6)
        self.mode_box.bind("<<ComboboxSelected>>",lambda _:self.refresh_cards())

        main=ttk.Panedwindow(outer,orient="horizontal");main.pack(fill="both",expand=True,pady=6)
        left=ttk.Frame(main);main.add(left,weight=5)
        right=ttk.Frame(main,padding=7);main.add(right,weight=4)
        self.heading=ttk.Label(left,text="画像を選択してください",font=("Yu Gothic",14,"bold"));self.heading.pack(anchor="w")
        self.info=ttk.Label(left,text="");self.info.pack(anchor="w")
        self.image_label=ttk.Label(left,anchor="center");self.image_label.pack(fill="both",expand=True)
        controls=ttk.Frame(left);controls.pack(fill="x",pady=5)
        ttk.Button(controls,text="← 前の画像",command=lambda:self.move(-1)).pack(side="left")
        ttk.Button(controls,text="保存",command=self.save_current).pack(side="left",padx=8)
        ttk.Button(controls,text="次の画像 →",command=lambda:self.move(1)).pack(side="left")
        ttk.Button(controls,text="全体集計（CSV＋Excel）",command=self.save_all).pack(side="right")
        ttk.Button(controls,text="保存済み集計を一覧表示",command=self.show_saved_summary).pack(side="right",padx=8)

        ttk.Label(right,text="札一覧｜札番号・決まり字",font=("Yu Gothic",12,"bold")).pack(anchor="w")
        self.cards=ttk.Treeview(right,columns=("id","prefix","color"),show="headings",height=11,selectmode="browse")
        for col,label,width in (("id","札番号",65),("prefix","決まり字",150),("color","色",52)):
            self.cards.heading(col,text=label);self.cards.column(col,width=width,anchor="center")
        self.cards.pack(fill="x",pady=3)
        selection=ttk.Frame(right);selection.pack(fill="x")
        ttk.Button(selection,text="選択札を未検出へ",command=self.add_missing).pack(side="left")
        ttk.Button(selection,text="選択札を正解札へ",command=self.assign_true).pack(side="left",padx=4)
        ttk.Button(selection,text="選択札を予測札へ",command=self.assign_pred).pack(side="left")
        grid=ttk.Frame(right);grid.pack(fill="x",pady=6)
        self.true_var=tk.StringVar();self.pred_var=tk.StringVar()
        ttk.Label(grid,text="正解札").grid(row=0,column=0,sticky="w")
        ttk.Entry(grid,textvariable=self.true_var,width=8).grid(row=0,column=1)
        ttk.Label(grid,text="予測札").grid(row=0,column=2,sticky="w")
        ttk.Entry(grid,textvariable=self.pred_var,width=8).grid(row=0,column=3)
        ttk.Button(grid,text="誤分類を追加",command=self.add_pair).grid(row=0,column=4,padx=5)
        self.pairs=tk.StringVar();self.missed=tk.StringVar();self.positions=tk.StringVar()
        for i,(label,var) in enumerate((("誤分類（正解>予測）",self.pairs),("未検出札番号",self.missed),("未検出位置（行-列）",self.positions)),start=1):
            ttk.Label(grid,text=label).grid(row=i,column=0,columnspan=2,sticky="w")
            ttk.Entry(grid,textvariable=var,width=40).grid(row=i,column=2,columnspan=3,sticky="ew",pady=2)
        ttk.Button(grid,text="誤分類を消去",command=lambda:self.pairs.set("")).grid(row=4,column=0,columnspan=2,sticky="w")
        ttk.Button(grid,text="未検出を消去",command=self.clear_missing).grid(row=4,column=2,columnspan=3,sticky="w")
        nums=ttk.Frame(right);nums.pack(fill="x",pady=5)
        self.actual=tk.StringVar(value="20");self.fp=tk.StringVar(value="0")
        ttk.Label(nums,text="実際の札枚数").pack(side="left")
        ttk.Entry(nums,textvariable=self.actual,width=5).pack(side="left",padx=5)
        ttk.Label(nums,text="余分な検出").pack(side="left")
        ttk.Entry(nums,textvariable=self.fp,width=5).pack(side="left",padx=5)
        self.memo=tk.StringVar()
        ttk.Label(right,text="メモ").pack(anchor="w")
        ttk.Entry(right,textvariable=self.memo).pack(fill="x")
        ttk.Label(right,text="未検出の札を一覧から選択 → 下の札枠をクリックすると位置を登録",foreground="#245DA2").pack(anchor="w",pady=4)
        board=ttk.Frame(right);board.pack(fill="x")
        self.board=[]
        for row in range(1,6):
            line=[]
            for col in range(1,5):
                btn=tk.Button(board,width=13,height=2,text=f"{row}-{col}",bg="#E6F0FB",
                              command=lambda r=row,c=col:self.board_click(r,c))
                btn.grid(row=row-1,column=col-1,padx=3,pady=3,sticky="nsew")
                line.append(btn)
            self.board.append(line)
        for col in range(4):board.grid_columnconfigure(col,weight=1)
        self.status=ttk.Label(right,text="20／100クラスの推論フォルダを選んでください",foreground="#425C75")
        self.status.pack(anchor="w",pady=9)
        self.refresh_cards()

    def selected_card(self):
        ids=self.cards.selection()
        return ids[0] if ids else None

    def current_mode(self,group=None):
        mode=self.mode_var.get()
        if mode!="auto":return mode
        if group is None and self.records:group=self.records[self.idx][0]
        if group:
            rel=str(group).lower().replace("\\","/")
            if "karuta100_labeled" in rel or "karuta100" in rel:return "100"
            for color in COLORS:
                if f"{color}20" in rel:return f"{color}20"
        return "100"

    def permitted(self):
        mode=self.current_mode()
        return sorted(self.master,key=lambda k:int(k)) if mode=="100" else list(self.groups[mode[:-2]])

    def refresh_cards(self):
        for item in self.cards.get_children():self.cards.delete(item)
        for card in self.permitted():
            entry=self.master[card]
            self.cards.insert("", "end", iid=card, values=(card,entry["kimariji"],COLORS[entry["color"]]))
        self.status.config(text=f"{self.current_mode()}クラス表示（札番号は百人一首001～100の通し番号）")

    def choose_folder(self):
        target=filedialog.askdirectory(initialdir=str(DEFAULT if DEFAULT.is_dir() else ROOT))
        if not target:return
        base=Path(target)
        sources=sorted(base.rglob("predictions.csv"))
        records=[];review={};group_names={}
        for source in sources:
            folder=source.parent
            images=sorted(folder.glob("*_pred.png")) or sorted((folder/"images").glob("*_pred.png"))
            if not images:continue
            with source.open(encoding="utf-8-sig",newline="") as f:
                counts=Counter(row["image"] for row in csv.DictReader(f))
            group_names[folder]=folder.relative_to(base).as_posix()
            review[folder]=load_review(folder)
            for path in images:
                name=path.name.removesuffix("_pred.png")+".png"
                records.append((folder,path,name,counts.get(name,0)))
        if not records:
            messagebox.showerror("見つかりません","predictions.csv と予測画像を含むフォルダを選択してください")
            return
        self.records=records;self.review=review;self.idx=0;self.base=base;self.group_names=group_names
        self.path.config(text=str(base))
        self.refresh_cards();self.show_current()

    def show_current(self):
        group,image,name,count=self.records[self.idx]
        self.heading.config(text=f"{self.idx+1}/{len(self.records)}  {name}")
        self.info.config(text=f"フォルダ: {group.name}  ／  予測数: {count}  ／  対象: {self.current_mode(group)}")
        entry=self.review[group].get(name,{})
        self.pairs.set(entry.get("misclassifications",""))
        self.missed.set(entry.get("missed_cards",""))
        self.positions.set(entry.get("missed_positions",""))
        self.fp.set(entry.get("false_positives","0"))
        self.actual.set(entry.get("actual_cards","20"))
        self.memo.set(entry.get("memo",""))
        img=Image.open(image).convert("RGB")
        img.thumbnail((810,760))
        self.picture=ImageTk.PhotoImage(img)
        self.image_label.config(image=self.picture)
        self.refresh_cards();self.render_board()
        self.status.config(text="入力済み" if entry else "未入力")

    def assign_true(self):
        card=self.selected_card()
        if card:self.true_var.set(card)
    def assign_pred(self):
        card=self.selected_card()
        if card:self.pred_var.set(card)
    def add_pair(self):
        try:
            a,b=cid(self.true_var.get()),cid(self.pred_var.get())
            if a not in self.permitted() or b not in self.permitted():
                raise ValueError("選択した20クラス／100クラスの範囲外です")
            self.pairs.set(",".join(tokens(self.pairs.get())+[a+">"+b]))
            self.true_var.set("");self.pred_var.set("")
        except ValueError as exc:messagebox.showerror("入力エラー",str(exc))
    def add_missing(self):
        card=self.selected_card()
        if card and card not in tokens(self.missed.get()):
            self.missed.set(",".join(tokens(self.missed.get())+[card]))
        self.render_board()
    def clear_missing(self):
        self.missed.set("");self.positions.set("");self.render_board()

    def board_click(self,r,c):
        pos=f"{r}-{c}"
        positions=tokens(self.positions.get())
        missed=tokens(self.missed.get())
        if pos in positions:
            index=positions.index(pos)
            del positions[index];del missed[index]
        else:
            card=self.selected_card()
            if not card:
                text=simpledialog.askstring("未検出札","この位置にある未検出の札番号を入力してください")
                if text is None:return
                try:card=cid(text)
                except ValueError as exc:messagebox.showerror("番号エラー",str(exc));return
            if card not in self.permitted():
                messagebox.showerror("札番号","選択したクラスに含まれない札です");return
            if card in missed:
                index=missed.index(card)
                if index<len(positions):
                    positions.pop(index)
                    missed.pop(index)
                else:
                    # Previously selected as missing without a position: move it
                    # to the positioned tail rather than treating as duplicate.
                    missed.pop(index)
            missed.append(card);positions.append(pos)
        self.missed.set(",".join(missed));self.positions.set(",".join(positions))
        self.render_board()

    def render_board(self):
        misses=tokens(self.missed.get());positions=tokens(self.positions.get())
        lookup={}
        for card,pos in zip(misses,positions):
            lookup[pos]=card
        for row in range(1,6):
            for col in range(1,5):
                pos=f"{row}-{col}"
                card=lookup.get(pos)
                btn=self.board[row-1][col-1]
                btn.config(text=(f"{pos}\n{card} {self.master[card]['kimariji']}" if card in self.master else pos),
                           bg="#F7D6D6" if card else "#E6F0FB")

    def collect(self):
        group,image,name,count=self.records[self.idx]
        allowed=set(self.permitted())
        pairs=parse_pairs(self.pairs.get())
        misses=[cid(t) for t in tokens(self.missed.get())]
        positions=tokens(self.positions.get())
        if len(set(misses))!=len(misses):
            raise ValueError("未検出札番号に重複があります")
        if len(set(positions))!=len(positions):
            raise ValueError("未検出位置に重複があります")
        if positions and len(positions)!=len(misses):
            raise ValueError("未検出位置は全未検出札に指定するか空欄にしてください")
        for pos in positions:
            chunks=pos.split("-")
            if len(chunks)!=2 or not all(x.isdigit() for x in chunks) or not(1<=int(chunks[0])<=5 and 1<=int(chunks[1])<=4):
                raise ValueError(f"位置は1-1から5-4で指定してください: {pos}")
        if any(a not in allowed or b not in allowed for a,b in pairs) or any(x not in allowed for x in misses):
            raise ValueError("選択した20／100クラスにない札番号が含まれています")
        if any(a in misses for a,_ in pairs):
            raise ValueError("誤分類札を未検出札に二重計上しないでください")
        try:fp=int(self.fp.get());actual=int(self.actual.get())
        except ValueError:raise ValueError("実際の札枚数・余分検出は整数で入力してください")
        if fp<0 or actual<0 or len(pairs)+fp>count:raise ValueError("予測数・誤分類数・余分検出数が矛盾しています")
        correct=count-len(pairs)-fp
        computed=count-fp+len(misses)
        if computed!=actual:
            raise ValueError(f"件数が一致しません：実際={actual}、検出数−余分検出＋未検出={computed}。入力を確認してください")
        return {"image":name,"predictions":count,"actual_cards":actual,"correct":correct,
                "misclassified_count":len(pairs),"missed_count":len(misses),"false_positives":fp,
                "misclassifications":",".join(f"{a}>{b}" for a,b in pairs),
                "missed_cards":",".join(misses),"missed_positions":",".join(positions),"memo":self.memo.get()}

    def save_current(self):
        if not self.records:return False
        try:row=self.collect()
        except ValueError as exc:messagebox.showerror("入力の確認",str(exc));return False
        folder=self.records[self.idx][0]
        self.review[folder][row["image"]]=row
        self.save_group(folder)
        self.status.config(text="保存しました")
        return True

    def move(self,delta):
        if not self.records or not self.save_current():return
        self.idx=(self.idx+delta)%len(self.records)
        self.show_current()

    def save_group(self,group):
        rows=sorted(self.review[group].values(),key=lambda r:r["image"])
        write_csv(group/REVIEW_FILE,rows,FIELDS)
        totals={k:sum(int(r.get(k) or 0) for r in rows)
                for k in ("predictions","actual_cards","correct","misclassified_count","missed_count","false_positives")}
        write_csv(group/"error_summary.csv",[
            {"prediction_folder":str(group),"reviewed_images":len(rows),
             "total_images":sum(x[0]==group for x in self.records),**totals}
        ],["prediction_folder","reviewed_images","total_images",*totals])

        misses=Counter();pairs=Counter();positions=Counter()
        for row in rows:
            misses.update(cid(x) for x in tokens(row.get("missed_cards","")))
            pairs.update(parse_pairs(row.get("misclassifications","")))
            positions.update(tokens(row.get("missed_positions","")))
        missed_rows=[{"card_id":card,"decision_prefix":self.master[card]["kimariji"],"color":COLORS[self.master[card]["color"]],"count":misses[card]}
                     for card in sorted(self.master,key=int)]
        pair_rows=[{"true_card":a,"true_kimariji":self.master[a]["kimariji"],
                    "predicted_card":b,"predicted_kimariji":self.master[b]["kimariji"],"count":n}
                   for (a,b),n in sorted(pairs.items())]
        pos_rows=[{"row":r,"column":c,"count":positions[f"{r}-{c}"]}
                  for r in range(1,6) for c in range(1,5)]
        write_csv(group/"missed_cards_count.csv",missed_rows,["card_id","decision_prefix","color","count"])
        write_csv(group/"misclassification_matrix.csv",pair_rows,
                  ["true_card","true_kimariji","predicted_card","predicted_kimariji","count"])
        write_csv(group/"missed_positions_count.csv",pos_rows,["row","column","count"])

        # Wide matrix: for 100 classes, full 100x100; also focused subset with errors.
        mode=self.current_mode(group)
        keys=list(self.groups[mode[:-2]]) if mode!="100" else sorted(self.master,key=int)
        cols=["正解＼予測",*[f"{c} {self.master[c]['kimariji']}" for c in keys]]
        matrix=[[f"{a} {self.master[a]['kimariji']}",*[pairs[(a,b)] for b in keys]] for a in keys]
        relevant=sorted({c for p in pairs for c in p},key=int)
        focus_header=["正解＼予測",*[f"{c} {self.master[c]['kimariji']}" for c in relevant]]
        focus=[[f"{a} {self.master[a]['kimariji']}",*[pairs[(a,b)] for b in relevant]] for a in relevant]
        # Per-color submatrices for 100 classes.
        tables={
            "集計":(["項目","数"],[[k,str(v)] for k,v in totals.items()]),
            "未検出札":(["札番号","決まり字","色","回数"],[
                [r["card_id"],r["decision_prefix"],r["color"],r["count"]] for r in missed_rows]),
            "誤分類一覧":(["正解札","正解决まり字","予測札","予測決まり字","回数"],[
                [r["true_card"],r["true_kimariji"],r["predicted_card"],r["predicted_kimariji"],r["count"]] for r in pair_rows]),
            "誤分類マトリクス":(cols,matrix),
            "誤分類抽出":(focus_header,focus),
            "位置5x4":(["行＼列","1","2","3","4"],[
                [str(r),*[positions[f"{r}-{col}"] for col in range(1,5)]] for r in range(1,6)]),
        }
        if mode=="100":
            for color,group_cards in self.groups.items():
                tables[f"{COLORS[color]}20札"] = (
                    ["正解＼予測",*[f"{c} {self.master[c]['kimariji']}" for c in group_cards]],
                    [[f"{a} {self.master[a]['kimariji']}",*[pairs[(a,b)] for b in group_cards]]
                     for a in group_cards])
        # Per-card kimariji summary has denominators only for reviewed GT if available;
        # counts are raw events, NOT error rates.
        by_kimariji=[
            [c,self.master[c]["kimariji"],misses[c],sum(n for (a,b),n in pairs.items() if a==c),
             sum(n for (a,b),n in pairs.items() if b==c)]
            for c in keys
        ]
        tables["決まり字集計"]=(["札番号","決まり字","未検出","誤分類（正解側）","誤分類（予測側）"],by_kimariji)
        write_csv(group/"kimariji_summary.csv",[
            {"card_id":c,"kimariji":prefix,"missed":m,"misclassified_as_true":t,"misclassified_as_prediction":p}
            for c,prefix,m,t,p in by_kimariji],
            ["card_id","kimariji","missed","misclassified_as_true","misclassified_as_prediction"])
        return tables

    def show_saved_summary(self):
        """Open the saved results without changing the current review."""
        from review_summary_window import open_summary
        open_summary(self.root,self.master,self.groups,self.base)

    def save_all(self):
        if not self.records or not self.save_current():return
        combined=[];warnings=[]
        for group,records in self.review.items():
            tables=self.save_group(group)
            warn=save_xlsx(group/"summary_report.xlsx",tables)
            if warn:warnings.append(f"{group.name}: {warn}")
            combined.append({"relative_prediction_folder":self.group_names[group],
                             "reviewed_images":len(records),
                             "total_images":sum(r[0]==group for r in self.records),
                             **{k:sum(int(v.get(k) or 0) for v in records.values())
                                for k in ("correct","misclassified_count","missed_count","false_positives")}})
        write_csv(self.base/"error_review_all_folders.csv",combined,list(combined[0]))
        text="CSV・集計表を保存しました。"
        if warnings:text+="\n\n"+"\n".join(warnings)
        messagebox.showinfo("集計完了",text)


def main():
    root=tk.Tk()
    ReviewApp(root)
    root.mainloop()


if __name__=="__main__":
    main()

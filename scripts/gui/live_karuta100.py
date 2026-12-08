"""Live 100-class karuta YOLO from Toshiba Teli BU160MCF via pytelicam.

Controls: Connect / Stop, confidence 25% or 50%, matching runtime smoothing,
snapshot PNG + predictions CSV. Uses the existing TeliCamera adapter and 100-card
metadata. Camera SDK operations and GPU inference run on one worker thread,
while all Tk operations remain on the GUI thread. Does not modify training data.

Run from repo root:
  uv run --no-sync python scripts/gui/live_karuta100.py
Optionally:
  uv run --no-sync python scripts/gui/live_karuta100.py --model runs/karuta100/trial_rgb_b32_960/weights/best.pt --camera-index 0
"""
from __future__ import annotations

import argparse
import csv
import queue
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageTk

SCRIPTS=Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0,str(SCRIPTS))
from gui.capture_karuta_video import TeliCamera
from inference.predict_green20 import RuntimePreprocessPredictor,select_font
from inference.predict_karuta100 import read_mapping,COLOR_NAMES,BORDER
from inference.prediction_filter import select_indices
from inference.prediction_history import append_record,HISTORY

ROOT=Path(__file__).resolve().parents[2]
DEFAULT_MODEL=ROOT/"runs/karuta100/trial_rgb_b32_960/weights/best.pt"
OUTPUT_ROOT=ROOT/"runs/karuta100_live"
FIELDS=("image","color","card_id","decision_prefix","confidence","x0","y0","x1","y1")
FONT=None


def unique_path(directory:Path, name:str) -> Path:
    candidate=directory/name
    if not candidate.exists():
        return candidate
    stem=Path(name).stem
    suffix=Path(name).suffix
    for k in range(1,10000):
        candidate=directory/f"{stem}_{k:03d}{suffix}"
        if not candidate.exists():
            return candidate
    raise FileExistsError("Too many saved images with the same name")


def detect_and_draw(frame:np.ndarray, model, lookup, conf:float, imgsz:int, filter_mode:str):
    params=dict(source=frame,imgsz=imgsz,conf=conf,device="0",verbose=False,max_det=100)
    if filter_mode!="none":
        # Only one camera/inference thread is active in this process.
        RuntimePreprocessPredictor.MODE=filter_mode
        params["predictor"]=RuntimePreprocessPredictor
    result=model.predict(**params)[0]
    canvas=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
    pen=ImageDraw.Draw(canvas)
    font=select_font(25)
    raw=list(result.boxes) if result.boxes is not None else []
    locations=[tuple(map(float,box.xyxy[0].tolist())) for box in raw]
    scores=[float(box.conf.item()) for box in raw]
    chosen=select_indices(locations,scores,max_cards=20,iou_threshold=.55,coverage_threshold=.80)
    rows=[]
    for idx in chosen:
        box=raw[idx]
        card=int(box.cls.item())+1
        if card not in lookup:
            raise ValueError(f"Unexpected class ID {card}")
        color,prefix=lookup[card]
        conf_score=scores[idx]
        x0,y0,x1,y1=locations[idx]
        rgb=BORDER[color]
        pen.rectangle((x0,y0,x1,y1),outline=(0,0,0),width=6)
        pen.rectangle((x0,y0,x1,y1),outline=rgb,width=3)
        label=f"{COLOR_NAMES[color]} {card:03d} ({prefix}) {conf_score:.1%}"
        if font:
            tx=max(0,int(x0));ty=max(0,int(y0)-33)
            region=pen.textbbox((tx,ty),label,font=font)
            pen.rectangle((region[0]-2,region[1]-2,region[2]+2,region[3]+2),fill=(0,0,0))
            pen.text((tx,ty),label,font=font,fill=(255,255,255))
        rows.append(dict(image="",color=COLOR_NAMES[color],card_id=f"{card:03d}",
                         decision_prefix=prefix,confidence=f"{conf_score:.5f}",
                         x0=round(x0,1),y0=round(y0,1),x1=round(x1,1),y1=round(y1,1)))
    return canvas,rows,len(raw)


class LiveApp(tk.Tk):
    def __init__(self,model_path:Path,camera_index:int,imgsz:int):
        super().__init__()
        self.title("競技かるた｜100クラス リアルタイムYOLO推論")
        self.geometry("1320x880")
        self.minsize(940,650)
        self.model_path=model_path.resolve()
        self.camera_index=camera_index
        self.imgsz=imgsz
        self.stop_event=threading.Event()
        self.worker=None
        self.messages=queue.Queue(maxsize=3)
        self.confidence=tk.StringVar(value="25%")
        self.filter_choice=tk.StringVar(value="rgb")
        self.running=False
        self.threshold=.25
        self.latest=None
        self.photo=None
        self.session_started=None
        self.session_tick=None
        self.frame_count=0
        self.output=None
        self.lookup=read_mapping()
        self._build()
        self.protocol("WM_DELETE_WINDOW",self._close)
        self.after(60,self._poll)

    def _build(self):
        wrapper=ttk.Frame(self,padding=12)
        wrapper.pack(fill="both",expand=True)
        ttk.Label(wrapper,text="百人一首100クラス｜ライブ推論",
                  font=("Yu Gothic UI",20,"bold")).pack(anchor="w")
        ttk.Label(wrapper,text=f"Model: {self.model_path}",foreground="#39618b").pack(anchor="w",pady=(2,12))
        settings=ttk.Frame(wrapper);settings.pack(fill="x",pady=3)
        self.connect_btn=ttk.Button(settings,text="カメラ接続・推論開始",command=self.start)
        self.connect_btn.pack(side="left")
        self.stop_btn=ttk.Button(settings,text="停止",command=self.stop,state="disabled")
        self.stop_btn.pack(side="left",padx=8)
        ttk.Label(settings,text="信頼度").pack(side="left",padx=(18,4))
        self.conf_box=ttk.Combobox(settings,textvariable=self.confidence,
                                  values=("25%","50%"),state="readonly",width=7)
        self.conf_box.pack(side="left")
        ttk.Label(settings,text="入力処理").pack(side="left",padx=(15,4))
        self.filter_box=ttk.Combobox(settings,textvariable=self.filter_choice,
                                    values=("rgb","gray","none"),state="readonly",width=8)
        self.filter_box.pack(side="left")
        ttk.Label(settings,text=f"imgsz={self.imgsz}").pack(side="left",padx=12)
        self.snapshot_btn=ttk.Button(settings,text="このフレームをPNG保存",command=self.snapshot,state="disabled")
        self.snapshot_btn.pack(side="right")
        self.preview=ttk.Label(wrapper,text="カメラ接続・推論開始を押してください",anchor="center",relief="groove")
        self.preview.pack(fill="both",expand=True,pady=(10,6))
        self.info=ttk.Label(wrapper,text="FPS — | 推論 — ms | 検出 — 枚",font=("Yu Gothic UI",13))
        self.info.pack(anchor="w")
        self.status=ttk.Label(wrapper,text="カメラのほかの撮影GUIは終了してから接続してください。",
                              foreground="#54708b")
        self.status.pack(anchor="w",pady=(6,0))
        self.conf_box.bind("<<ComboboxSelected>>",self._update_confidence)

    def _update_confidence(self,_event=None):
        self.threshold=.50 if self.confidence.get()=="50%" else .25
        self.status.config(text=f"信頼度 {self.confidence.get()}：次フレームから反映します")

    def start(self):
        if self.worker and self.worker.is_alive():
            return
        if not self.model_path.is_file():
            messagebox.showerror("モデルなし",f"学習済みモデルが見つかりません:\n{self.model_path}")
            return
        self.stop_event.clear()
        self.running=True
        self.latest=None
        self.frame_count=0
        self.session_tick=time.perf_counter()
        self.session_started=datetime.now().astimezone()
        stamp=self.session_started.strftime("%Y%m%d_%H%M%S")
        base=OUTPUT_ROOT/f"session_{stamp}"
        suffix=1
        while base.exists():
            base=OUTPUT_ROOT/f"session_{stamp}_{suffix:02d}"
            suffix+=1
        self.output=base
        # Create output only on first snapshot, not on starting the camera.
        self.connect_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.snapshot_btn.configure(state="disabled")
        self.filter_box.configure(state="disabled")
        self.status.configure(text="GPUモデルとカメラを初期化しています…")
        self._update_confidence()
        self.active_filter=self.filter_choice.get()
        self.worker=threading.Thread(target=self._work,args=(self.active_filter,),daemon=True)
        self.worker.start()

    def _work(self,filter_mode):
        cam=None
        try:
            from ultralytics import YOLO
            model=YOLO(str(self.model_path))
            if len(model.names)!=100:
                raise ValueError(f"モデルのクラス数が100ではありません: {len(model.names)}")
            cam=TeliCamera(self.camera_index)
            prev=time.perf_counter()
            fps=0.
            while not self.stop_event.is_set():
                frame=cam.read()
                t0=time.perf_counter()
                # Read a plain numeric value, not a Tk variable, from the worker.
                threshold=self.threshold
                picture,rows,n_raw=detect_and_draw(frame,model,self.lookup,threshold,
                                                   self.imgsz,filter_mode)
                done=time.perf_counter()
                period=max(done-prev,1e-6)
                instant=1/period
                fps=.75*fps+.25*instant if fps else instant
                prev=done
                self.frame_count+=1
                payload=("frame",frame,picture,rows,n_raw,threshold,round((done-t0)*1000,1),fps)
                try:
                    self.messages.put_nowait(payload)
                except queue.Full:
                    try:self.messages.get_nowait()
                    except queue.Empty:pass
                    try:self.messages.put_nowait(payload)
                    except queue.Full:pass
        except Exception as exc:
            self.messages.put(("error",f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=2)}"))
        finally:
            if cam is not None:
                cam.close()
            self.messages.put(("stopped",))

    def _poll(self):
        try:
            while True:
                event=self.messages.get_nowait()
                if event[0]=="frame":
                    _,frame,canvas,rows,n_raw,conf,ms,fps=event
                    self.latest=(frame.copy(),canvas.copy(),[dict(r) for r in rows],conf,ms)
                    w=max(1,self.preview.winfo_width()-12)
                    h=max(1,self.preview.winfo_height()-12)
                    display=canvas.copy()
                    display.thumbnail((w,h))
                    self.photo=ImageTk.PhotoImage(display)
                    self.preview.configure(image=self.photo,text="")
                    self.info.configure(text=f"実測FPS {fps:.1f} ｜ 推論 {ms:.0f} ms ｜ "
                                             f"検出 {len(rows)} 枚（候補 {n_raw}）｜ 信頼度 {conf:.0%}")
                    self.snapshot_btn.configure(state="normal")
                elif event[0]=="error":
                    self.status.configure(text=event[1])
                    messagebox.showerror("カメラ／推論エラー",event[1])
                elif event[0]=="stopped":
                    self.running=False
                    self.connect_btn.configure(state="normal")
                    self.stop_btn.configure(state="disabled")
                    self.filter_box.configure(state="readonly")
                    self._write_session_history()
        except queue.Empty:
            pass
        if self.winfo_exists():
            self.after(60,self._poll)

    def snapshot(self):
        if self.latest is None:return
        original,annotated,records,conf,ms=self.latest
        directory=self.output
        directory.mkdir(parents=True,exist_ok=True)
        name=datetime.now().astimezone().strftime("capture_%Y%m%d_%H%M%S_%f")
        filename=name+".png"
        raw_path=directory/filename
        pred_path=directory/(name+"_pred.png")
        if raw_path.exists() or pred_path.exists():
            messagebox.showerror("ファイル重複","保存先に同名のファイルがあります。")
            return
        # Original is the sensor RGB-converted frame (without labels/smoothing).
        success,buffer=cv2.imencode(".png",original)
        if not success:raise RuntimeError("PNG encoding failed")
        buffer.tofile(str(raw_path))
        annotated.save(pred_path)
        record_path=directory/"predictions.csv"
        existing=[]
        if record_path.is_file():
            with record_path.open(encoding="utf-8-sig",newline="") as f:
                existing=list(csv.DictReader(f))
        for row in records:
            row["image"]=filename
        existing.extend(records)
        with record_path.open("w",encoding="utf-8-sig",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(existing)
        self.status.configure(text=f"保存: {directory} ／ {filename} ／ {len(records)}札")

    def stop(self):
        if self.worker and self.worker.is_alive():
            self.stop_event.set()
            self.stop_btn.configure(state="disabled")
            self.status.configure(text="カメラ停止中…")

    def _write_session_history(self):
        if self.session_started is None:
            return
        elapsed=round(time.perf_counter()-(self.session_tick or time.perf_counter()),2)
        total=int(round(elapsed));h,rem=divmod(total,3600);m,s=divmod(rem,60)
        finished=datetime.now().astimezone()
        record=dict(
            run_id="live_"+self.session_started.strftime("%Y%m%d_%H%M%S_%f"),
            activity="YOLO100ライブ推論",status="completed",
            started_at=self.session_started.isoformat(timespec="seconds"),
            finished_at=finished.isoformat(timespec="seconds"),
            elapsed_hms=f"{h:02d}:{m:02d}:{s:02d}",elapsed_seconds=elapsed,
            model=str(self.model_path),source=f"TeliCamera index {self.camera_index}",
            output=str(self.output),imgsz=self.imgsz,
            conf="25%/50%（GUIで変更可能）",
            input_filter=getattr(self,"active_filter",self.filter_choice.get()),
            geometry_enabled=False,max_cards=20,
            command="live_karuta100.py",
            frames_processed=self.frame_count,error="")
        try:
            append_record(record)
            self.status.configure(text=f"停止しました。履歴: {HISTORY}")
        except Exception as exc:
            self.status.configure(text=f"停止しました。履歴の書き込みに失敗: {exc}")
        self.session_started=None

    def _close(self):
        if self.worker and self.worker.is_alive():
            self.stop_event.set()
            # Joining keeps Tk active and can block on unresponsive camera SDK.
            self.status.configure(text="カメラ停止処理中…")
            self.after(150,self._close_after_stop)
            return
        self.destroy()

    def _close_after_stop(self):
        if self.worker and self.worker.is_alive():
            self.after(150,self._close_after_stop)
        else:
            self.destroy()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,default=DEFAULT_MODEL)
    parser.add_argument("--camera-index",type=int,default=0)
    parser.add_argument("--imgsz",type=int,default=960)
    args=parser.parse_args()
    if args.imgsz<32 or args.camera_index<0:
        parser.error("Invalid camera-index or imgsz")
    model=(args.model if args.model.is_absolute() else ROOT/args.model)
    app=LiveApp(model,args.camera_index,args.imgsz)
    app.mainloop()


if __name__=="__main__":
    main()

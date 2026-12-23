"""AprilTag + YOLO100 live monitoring with short-lived identity memory.

AprilTag runs in the camera thread; YOLO runs independently at a configurable
interval on the latest camera frame. Detection memory is *display assistance*,
NOT proof that a card remains present. Missing tracks expire automatically.
After the first valid calibration, tag detection stops until manual recalibration.
WARNING: cached coordinates become invalid if the board or camera moves.

Tag layout: 0=top-left, 1=top-right, 2=bottom-left, 3=bottom-right.
Run: uv run --no-sync python scripts/gui/apriltag_yolo_live.py
"""
from __future__ import annotations

import argparse
import csv
import json
import queue
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageTk

SCRIPTS=Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0,str(SCRIPTS))

from gui.capture_karuta_video import TeliCamera
from gui.apriltag_board_calibration import make_detector,detect
from gui.apriltag_yolo_board import detect_cards
from inference.predict_green20 import select_font
from inference.predict_karuta100 import read_mapping,COLOR_NAMES,BORDER

ROOT=Path(__file__).resolve().parents[2]
MODEL=ROOT/"runs/karuta100/trial_rgb_b32_960/weights/best.pt"
OUTPUT=ROOT/"runs/apriltag_yolo_live"
FIELDS=["card_id","decision_prefix","color","confidence","center_x_mm","center_y_mm",
        "age_sec","status","source","center_x_px","center_y_px","inside_tag_rectangle"]
FONT=select_font(20)


REFERENCE_MODES={"内側の角":"inner_corners","中心":"centers","外側の角":"outer_corners"}


def board_reference_transform(tags,width,height,reference="inner_corners"):
    """Select reference points using the board's projective coordinate axes."""
    order=(0,1,3,2)
    if not all(k in tags for k in order):
        return None,None
    centers=np.float32([tags[k].mean(axis=0) for k in order])
    unit=np.float32([(0,0),(1,0),(1,1),(0,1)])
    if not cv2.isContourConvex(centers) or abs(cv2.contourArea(centers))<100:
        return None,None
    provisional=cv2.getPerspectiveTransform(centers,unit)
    if not np.isfinite(provisional).all() or abs(np.linalg.det(provisional))<1e-12:
        return None,None
    if reference not in REFERENCE_MODES.values():
        raise ValueError(f"Unknown calibration reference: {reference}")
    selected=[]
    for k,sign in zip(order,((-1,-1),(1,-1),(1,1),(-1,1))):
        corners=np.float32(tags[k])
        normalized=cv2.perspectiveTransform(corners.reshape(-1,1,2),provisional).reshape(-1,2)
        if reference=="centers":
            selected.append(corners.mean(axis=0))
        else:
            scores=normalized @ np.array(sign)
            selected.append(corners[np.argmin(scores) if reference=="inner_corners" else np.argmax(scores)])
    points=np.float32(selected)
    if (not cv2.isContourConvex(points) or abs(cv2.contourArea(points))<100 or
            cv2.contourArea(points,oriented=True)*cv2.contourArea(centers,oriented=True)<=0):
        return None,None
    H=cv2.getPerspectiveTransform(points,np.float32([(0,0),(width,0),(width,height),(0,height)]))
    if not np.isfinite(H).all() or abs(np.linalg.det(H))<1e-10:
        return None,None
    return H,np.linalg.inv(H)


def frame_to_board(px,py,H):
    p=np.float32([[[px,py]]])
    q=cv2.perspectiveTransform(p,H)[0,0]
    return float(q[0]),float(q[1])


def board_to_frame(x,y,inverse):
    p=np.float32([[[x,y]]])
    q=cv2.perspectiveTransform(p,inverse)[0,0]
    return float(q[0]),float(q[1])


def pick_tracks(tracks, now, ttl, latest_scan_id):
    result=[]
    for card,t in tracks.items():
        age=max(0.,now-t["seen_at"])
        if age<=ttl:
            row=dict(t["row"])
            confirmed=(t["scan_id"]==latest_scan_id)
            row.update(age_sec=round(age,2),
                       status="最新YOLO" if confirmed else "前回補完(未確認)",
                       source="detected" if confirmed else "memory")
            result.append(row)
    return sorted(result,key=lambda r:int(r["card_id"]))


def annotate(preview,rows,inverse,width,height):
    """Draw at preview resolution to keep Tk fast."""
    image=Image.fromarray(cv2.cvtColor(preview,cv2.COLOR_BGR2RGB))
    paint=ImageDraw.Draw(image)
    if inverse is None:
        return image
    # width is (orig_width,orig_height) and height is (preview_width,preview_height)
    orig_w,orig_h=width
    disp_w,disp_h=height
    sx=disp_w/orig_w
    sy=disp_h/orig_h
    for rec in rows:
        x,y=board_to_frame(float(rec["center_x_mm"]),float(rec["center_y_mm"]),inverse)
        if not (np.isfinite(x) and np.isfinite(y)):
            continue
        x*=sx;y*=sy
        if not (-25<=x<disp_w+25 and -25<=y<disp_h+25):
            continue
        fresh=rec["source"]=="detected"
        color=(25,205,90) if fresh else (255,175,55)
        paint.ellipse((x-7,y-7,x+7,y+7),outline=color,width=3)
        label=f'{rec["card_id"]} {rec["decision_prefix"]}'
        if not fresh: label+=" [前回]"
        if FONT:
            tx=max(0,int(x+8))
            ty=max(0,int(y-25))
            bb=paint.textbbox((tx,ty),label,font=FONT)
            paint.rectangle((bb[0]-2,bb[1]-2,bb[2]+2,bb[3]+2),fill=(15,20,24))
            paint.text((tx,ty),label,font=FONT,fill=color)
    return image


def save_image(path,img):
    ok,data=cv2.imencode(".png",img)
    if not ok:raise RuntimeError("PNG encoding failed")
    data.tofile(str(path))


class App(tk.Tk):
    def __init__(self,args):
        super().__init__()
        self.args=args
        self.title("AprilTag × YOLO100｜リアルタイム監視・前回認識補完")
        self.geometry("1440x920")
        self.minsize(1050,720)
        self.mapping=read_mapping()
        self.model_path=(args.model if args.model.is_absolute() else ROOT/args.model).resolve()
        self.stop_event=threading.Event()
        self.scan_now=threading.Event()
        self.lock=threading.Lock()
        self.events=queue.Queue()
        self.worker_camera=None
        self.worker_yolo=None
        self.latest_frame=None
        self.latest_view=None
        self.cached_h=None
        self.calibration_generation=0
        self.cached_tags={}
        self.cached_tag_time=None
        self.last_calibration_live=False
        self.tracks={}
        self.latest_scan_id=0
        self.capture_info=None
        self.running=False
        self.threshold=.25
        self.interval=.5
        self.ttl=1.5
        self.width_mm=350.
        self.height_mm=330.
        self.reference="inner_corners"
        self.reference_var=tk.StringVar(value="内側の角")
        self.width_var=tk.StringVar(value="")
        self.height_var=tk.StringVar(value="")
        self.conf_var=tk.StringVar(value="25%")
        self.interval_var=tk.StringVar(value="0.5")
        self.ttl_var=tk.StringVar(value="1.5")
        self.status=tk.StringVar(value="選択した基準点間の実測距離を設定してください。札が未検出なら前回結果を短時間だけ保持します。")
        self.metrics=tk.StringVar(value="カメラ — FPS | AprilTag —/4 | YOLO — | 記憶 —")
        self.timing_text=tk.StringVar(value='推論時間内訳：計測待ち')
        self.photo=None
        self._build()
        self.after(90,self._poll)
        self.protocol("WM_DELETE_WINDOW",self.close)

    def _build(self):
        outer=ttk.Frame(self,padding=10)
        outer.pack(fill="both",expand=True)
        ttk.Label(outer,text="AprilTag × YOLO100｜連続監視",
                  font=("Yu Gothic UI",20,"bold")).pack(anchor="w")
        ttk.Label(outer,text="緑=YOLOによる直近の認識  /  オレンジ=前回認識の一時保持（存在を保証しません）",
                  foreground="#325f86").pack(anchor="w",pady=(3,8))
        reference_bar=ttk.Frame(outer);reference_bar.pack(fill="x",pady=(0,5))
        ttk.Label(reference_bar,text="AprilTag座標基準").pack(side="left",padx=(5,6))
        self.reference_box=ttk.Combobox(reference_bar,textvariable=self.reference_var,values=tuple(REFERENCE_MODES),width=12,state="readonly")
        self.reference_box.pack(side="left")
        self.reference_box.bind("<<ComboboxSelected>>",self.reference_changed)
        ttk.Label(reference_bar,text="選択した基準点間の実測寸法を入力（角は黒枠、白余白を除く）").pack(side="left",padx=10)
        setting=ttk.Frame(outer);setting.pack(fill="x")
        for title,var,width in (("基準点 横(mm)",self.width_var,8),("基準点 縦(mm)",self.height_var,8)):
            ttk.Label(setting,text=title).pack(side="left",padx=(5,3))
            ttk.Entry(setting,textvariable=var,width=width).pack(side="left")
        ttk.Label(setting,text="信頼度").pack(side="left",padx=(12,4))
        box=ttk.Combobox(setting,textvariable=self.conf_var,values=("25%","50%"),width=6,state="readonly")
        box.pack(side="left")
        ttk.Label(setting,text="YOLO間隔(秒)").pack(side="left",padx=(10,3))
        ttk.Combobox(setting,textvariable=self.interval_var,values=("0.05","0.1","0.2","0.5","1.0","2.0"),
                     width=5,state="readonly").pack(side="left")
        ttk.Label(setting,text="補完期限(秒)").pack(side="left",padx=(10,3))
        ttk.Combobox(setting,textvariable=self.ttl_var,values=("0.5","1.0","1.5","2.0"),
                     width=5,state="readonly").pack(side="left")
        ttk.Button(setting,text="設定を反映",command=self.apply_settings).pack(side="left",padx=10)
        ttk.Label(setting,text=f"imgsz={self.args.imgsz} / RGB平滑化").pack(side="left")

        controls=ttk.Frame(outer);controls.pack(fill="x",pady=(8,6))
        self.start_btn=ttk.Button(controls,text="カメラ接続・監視開始",command=self.start)
        self.start_btn.pack(side="left")
        self.stop_btn=ttk.Button(controls,text="停止",command=self.stop,state="disabled")
        self.stop_btn.pack(side="left",padx=5)
        self.scan_btn=ttk.Button(controls,text="今すぐYOLO再認識",command=self.force_scan,state="disabled")
        self.scan_btn.pack(side="left",padx=10)
        self.recal_btn=ttk.Button(controls,text="AprilTag再認識",command=self.recalibrate,state="disabled")
        self.recal_btn.pack(side="left",padx=5)
        ttk.Button(controls,text="記憶をクリア",command=self.clear).pack(side="left")
        self.save_btn=ttk.Button(controls,text="現在の認識結果を保存",command=self.save,state="disabled")
        self.save_btn.pack(side="right")

        split=ttk.Panedwindow(outer,orient="horizontal");split.pack(fill="both",expand=True)
        left=ttk.Frame(split);right=ttk.Frame(split)
        split.add(left,weight=7);split.add(right,weight=3)
        self.preview=ttk.Label(left,text="カメラ接続・監視開始を押してください",
                               anchor="center",relief="groove")
        self.preview.pack(fill="both",expand=True)
        ttk.Label(right,text="札番号・決まり字・盤面座標",
                  font=("Yu Gothic UI",12,"bold")).pack(anchor="w")
        cols=("id","kimari","mm","age","state")
        self.table=ttk.Treeview(right,columns=cols,show="headings")
        for name,head,width in (("id","札",50),("kimari","決まり字",95),
                                ("mm","中心(mm)",125),("age","経過(s)",62),("state","状態",132)):
            self.table.heading(name,text=head)
            self.table.column(name,width=width,stretch=False,anchor="center")
        self.table.pack(fill="both",expand=True)
        scroll=ttk.Scrollbar(right,command=self.table.yview)
        self.table.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right",fill="y")
        ttk.Label(outer,textvariable=self.metrics,font=("Yu Gothic UI",13,"bold")).pack(anchor="w",pady=6)
        ttk.Label(outer,textvariable=self.timing_text,font=("Yu Gothic UI",11),wraplength=1300).pack(anchor="w")
        ttk.Label(outer,textvariable=self.status,foreground="#405e79",wraplength=1200).pack(anchor="w")

    def reference_changed(self,event=None):
        if self.running:
            return
        self.width_var.set("")
        self.height_var.set("")
        self.status.set(f"{self.reference_var.get()}を選択：基準点間の横幅・縦幅を実測して入力してください。")

    def apply_settings(self):
        try:
            w=float(self.width_var.get());h=float(self.height_var.get())
            interval=float(self.interval_var.get());ttl=float(self.ttl_var.get())
        except ValueError:
            messagebox.showerror("入力エラー","距離・間隔・補完期限は数値で指定してください")
            return False
        if not(0<w<10000 and 0<h<10000 and .05<=interval<=3 and .25<=ttl<=3):
            messagebox.showerror("設定エラー","距離と間隔・補完期限を確認してください")
            return False
        reference=REFERENCE_MODES[self.reference_var.get()]
        if self.running and (w!=self.width_mm or h!=self.height_mm or reference!=self.reference):
            messagebox.showinfo("距離変更","座標基準・基準点間距離の変更はカメラ再接続後に反映されます")
            return False
        self.width_mm=w;self.height_mm=h
        self.reference=reference
        self.interval=interval;self.ttl=ttl
        self.threshold=.5 if self.conf_var.get()=="50%" else .25
        self.status.set(f"設定を反映：YOLO {interval}s間隔、記憶の期限 {ttl}s、信頼度 {self.threshold:.0%}")
        return True

    def start(self):
        if self.running:return
        if not self.apply_settings():return
        if not self.model_path.is_file():
            messagebox.showerror("モデルなし",f"学習済みモデルが見つかりません:\n{self.model_path}")
            return
        try:make_detector()
        except Exception as exc:
            messagebox.showerror("AprilTag検出器",str(exc))
            return
        self.last_yolo=None
        self.timing_text.set('推論時間内訳：計測待ち')
        self.stop_event.clear()
        self.scan_now.set()
        with self.lock:
            self.tracks.clear()
            self.latest_scan_id=0
            self.latest_frame=None
            self.latest_view=None
            self.cached_h=None
            self.calibration_generation+=1
            self.cached_tags={}
            self.cached_tag_time=None
            self.last_calibration_live=False
        self.running=True
        self.start_btn.configure(state="disabled")
        self.reference_box.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.scan_btn.configure(state="normal")
        self.recal_btn.configure(state="normal")
        self.status.set("カメラとYOLOを初期化中。AprilTag 4枚の認識後に座標を固定します。")
        self.worker_camera=threading.Thread(target=self._camera,daemon=True)
        self.worker_yolo=threading.Thread(target=self._yolo,daemon=True)
        self.worker_camera.start()
        self.worker_yolo.start()

    def _camera(self):
        camera=None
        try:
            detector=make_detector()
            camera=TeliCamera(self.args.camera_index)
            last=time.monotonic()
            last_preview=0.
            fps=0.
            while not self.stop_event.is_set():
                raw=camera.read()
                with self.lock:
                    generation=self.calibration_generation
                    needs_calibration=self.cached_h is None
                found=detect(raw,detector) if needs_calibration else {}
                detected_H,_=board_reference_transform(found,self.width_mm,self.height_mm,self.reference) if needs_calibration else (None,None)
                now=time.monotonic()
                with self.lock:
                    if generation!=self.calibration_generation:
                        continue
                    if detected_H is not None:
                        self.cached_h=detected_H.copy()
                        self.cached_tags={k:v.copy() for k,v in found.items()}
                        self.cached_tag_time=now
                    H=None if self.cached_h is None else self.cached_h.copy()
                    tags=self.cached_tags if H is not None else found
                    locked=H is not None
                    tag_age=None if self.cached_tag_time is None else now-self.cached_tag_time
                inv=None if H is None else np.linalg.inv(H)
                delta=max(now-last,.001);last=now
                fps=(.8*fps+.2/delta) if fps else 1/delta
                # Keep raw+homography bound to the same instant.
                with self.lock:
                    if generation!=self.calibration_generation:
                        continue
                    self.latest_frame=(raw.copy(),None if H is None else H.copy(),now,generation)
                    self.capture_info=(len(tags),fps,locked,tag_age)
                    tracks={k:dict(v) for k,v in self.tracks.items()}
                    latest_scan_id=self.latest_scan_id
                # Preview at about 12 FPS: AprilTag detection and frame capture run
                # independently at full speed, avoiding unnecessary PIL rendering.
                if now-last_preview<0.08:
                    continue
                last_preview=now
                h,w=raw.shape[:2]
                scale=min(1.,860/w,690/h)
                dw=max(1,round(w*scale));dh=max(1,round(h*scale))
                vis=cv2.resize(raw,(dw,dh),interpolation=cv2.INTER_AREA) if scale<1 else raw.copy()
                for key,box in tags.items():
                    scaled=np.rint(box*np.array([dw/w,dh/h])).astype(np.int32)
                    cv2.polylines(vis,[scaled],True,(45,215,70),2,cv2.LINE_AA)
                    anchor=tuple(np.mean(scaled,axis=0).astype(int))
                    cv2.putText(vis,f"ID {key}",anchor,cv2.FONT_HERSHEY_SIMPLEX,.65,(50,240,240),2)
                if inv is not None:
                    outline=cv2.perspectiveTransform(np.float32([[[0,0],[self.width_mm,0],[self.width_mm,self.height_mm],[0,self.height_mm]]]),inv)[0]
                    outline=np.rint(outline*np.array([dw/w,dh/h])).astype(np.int32)
                    cv2.polylines(vis,[outline],True,(255,190,40),2,cv2.LINE_AA)
                    for point in outline:
                        cv2.circle(vis,tuple(point),5,(0,0,255),-1)
                active=pick_tracks(tracks,now,self.ttl,latest_scan_id) if inv is not None else []
                picture=annotate(vis,active,inv,(w,h),(dw,dh))
                with self.lock:
                    if generation!=self.calibration_generation:
                        continue
                    self.latest_view=(raw.copy(),picture,active,None if H is None else H.copy(),now,
                                      locked,tag_age)
                if self.events.qsize()<2:
                    self.events.put_nowait(("frame",))
        except Exception as exc:
            self.events.put(("error",f"カメラ処理: {type(exc).__name__}: {exc}\n{traceback.format_exc(limit=2)}"))
            self.stop_event.set()
        finally:
            if camera is not None:
                try:camera.close()
                except Exception:pass
            self.events.put(("camera_stopped",))

    def _yolo(self):
        timing_file=None
        try:
            from ultralytics import YOLO
            model=YOLO(str(self.model_path))
            if len(model.names)!=100:
                raise ValueError(f"モデルのクラス数が100ではありません（{len(model.names)}）")
            folder=OUTPUT/('timing_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
            folder.mkdir(parents=True,exist_ok=False)
            timing_file=(folder/'timing.csv').open('w',encoding='utf-8-sig',newline='')
            writer=None
            print(f'Timing CSV: {folder / "timing.csv"}',flush=True)
            last_scan=0.
            while not self.stop_event.is_set():
                now=time.monotonic()
                if now-last_scan<self.interval and not self.scan_now.is_set():
                    self.stop_event.wait(.02)
                    continue
                self.scan_now.clear()
                with self.lock:
                    snapshot=self.latest_frame
                if snapshot is None:
                    self.stop_event.wait(.05)
                    continue
                raw,H,captured,generation=snapshot
                if H is None:
                    self.stop_event.wait(.1)
                    continue
                previous=last_scan
                last_scan=time.monotonic()
                start=last_scan
                timing={}
                rows,_=detect_cards(raw,model,self.mapping,H,self.args.imgsz,self.threshold,timing=timing)
                done=time.monotonic()
                # A completed YOLO result is associated with its captured frame.
                # Avoid treating old predictions as fresh if inference stalls.
                if done-captured>max(self.ttl,.8):
                    continue
                fresh={}
                for row in rows:
                    if not np.isfinite([row["center_x_mm"],row["center_y_mm"]]).all():
                        continue
                    row["inside_tag_rectangle"]=(0<=row["center_x_mm"]<=self.width_mm and 0<=row["center_y_mm"]<=self.height_mm)
                    card=row["card_id"]
                    if card not in fresh or float(row["confidence"])>float(fresh[card]["confidence"]):
                        fresh[card]=row
                with self.lock:
                    if generation!=self.calibration_generation:
                        continue
                    self.latest_scan_id+=1
                    scan_id=self.latest_scan_id
                    for card,row in fresh.items():
                        self.tracks[card]={"row":row,"seen_at":captured,"scan_id":scan_id}
                    self.tracks={key:t for key,t in self.tracks.items() if done-t["seen_at"]<=self.ttl}
                timing["tracking_ms"]=(time.monotonic()-done)*1000
                timing["total_ms"]=(time.monotonic()-start)*1000
                timing["interval_ms"]=(start-previous)*1000 if previous else None
                record={"timestamp":datetime.now().isoformat(timespec="milliseconds"),"scan_id":scan_id,"cards":len(fresh),**timing}
                if writer is None:
                    writer=csv.DictWriter(timing_file,fieldnames=list(record))
                    writer.writeheader()
                writer.writerow({k:round(v,4) if isinstance(v,float) else v for k,v in record.items()})
                timing_file.flush()
                line=" | ".join(f"{k}={v:.2f}" for k,v in timing.items() if v is not None)
                print(f"YOLO {scan_id}: {line}",flush=True)
                self.events.put(("yolo",len(fresh),round((done-start)*1000,1),timing))
        except Exception as exc:
            self.events.put(("error",f"YOLO処理: {type(exc).__name__}: {exc}\n{traceback.format_exc(limit=2)}"))
            self.stop_event.set()
        finally:
            if timing_file is not None:timing_file.close()
            self.events.put(("yolo_stopped",))

    def _poll(self):
        yolo_msg=None
        errors=[]
        # Prevent Tk starvation regardless of camera FPS.
        for _ in range(12):
            try:event=self.events.get_nowait()
            except queue.Empty:break
            if event[0]=="yolo":yolo_msg=event
            elif event[0]=="error":errors.append(event[1])
        for error in errors:
            self.status.set(error)
            messagebox.showerror("接続／推論エラー",error)
        with self.lock:
            snapshot=self.latest_view
            info=self.capture_info
            remembered={k:dict(v) for k,v in self.tracks.items()}
        if snapshot is not None and self.running:
            raw,image,rows,H,ts,tag_live,tag_age=snapshot
            self.photo=ImageTk.PhotoImage(image)
            self.preview.configure(image=self.photo,text="")
            for item in self.table.get_children():self.table.delete(item)
            for r in rows:
                self.table.insert("","end",values=(r["card_id"],r["decision_prefix"],
                    f'({float(r["center_x_mm"]):.0f},{float(r["center_y_mm"]):.0f})',
                    f'{r["age_sec"]:.2f}',"確認" if r["source"]=="detected" else "前回（暫定）"))
            if info:
                tag_count,fps,tag_live,tag_age=info
                if yolo_msg is not None:
                    self.last_yolo=yolo_msg
                    t=yolo_msg[3]
                    interval="—" if t["interval_ms"] is None else f'{t["interval_ms"]:.1f}'
                    self.timing_text.set(f'前処理 {t["preprocess_ms"]:.1f} | 推論 {t["inference_ms"]:.1f} | 後処理 {t["postprocess_ms"]:.1f} | YOLO計 {t["yolo_total_ms"]:.1f} | 札選別 {t["card_filter_ms"]:.1f} | 座標・結果整理 {t["coordinate_rows_ms"]:.1f} | 全体 {t["total_ms"]:.1f} | 間隔 {interval} ms')
                last=getattr(self,"last_yolo",None)
                mode="座標: 固定済み" if tag_live else "座標: 認識待ち"
                result=(f"YOLO {last[2]:.0f}ms / {last[1]}枚" if last else "YOLO準備中")
                self.metrics.set(f"カメラ処理 {fps:.1f} FPS | AprilTag {tag_count}/4（{'固定' if tag_live else '探索'}） | {mode} ({self.reference_var.get()}) | {result}")
            self.save_btn.configure(state="normal" if H is not None else "disabled")
        if self.running and (not self.worker_camera.is_alive() and not self.worker_yolo.is_alive()):
            self.running=False
            self.start_btn.configure(state="normal")
            self.reference_box.configure(state="readonly")
            self.stop_btn.configure(state="disabled")
            self.scan_btn.configure(state="disabled")
            self.recal_btn.configure(state="disabled")
            self.save_btn.configure(state="disabled")
        if self.winfo_exists():self.after(90,self._poll)

    def recalibrate(self):
        if not self.running:
            return
        with self.lock:
            self.calibration_generation+=1
            self.cached_h=None
            self.cached_tags={}
            self.cached_tag_time=None
            self.latest_frame=None
            self.latest_view=None
            self.capture_info=None
            self.tracks.clear()
            self.latest_scan_id=0
        self.last_yolo=None
        for item in self.table.get_children():
            self.table.delete(item)
        self.save_btn.configure(state="disabled")
        self.scan_now.set()
        self.status.set("AprilTag再認識中：4枚を画角に入れてください。")

    def force_scan(self):
        if self.running:self.scan_now.set()

    def clear(self):
        with self.lock:
            self.tracks.clear()
            self.latest_scan_id=0
        self.status.set("記憶した札情報をクリアしました。次回のYOLO認識で再登録されます。")

    def stop(self):
        self.stop_event.set()
        self.stop_btn.configure(state="disabled")
        self.status.set("カメラ・YOLOを停止しています…")

    def save(self):
        with self.lock:
            snapshot=self.latest_view
        if snapshot is None or snapshot[3] is None:
            messagebox.showwarning("保存不可","AprilTagが一度4/4検出され盤面座標が取得されてから保存できます")
            return
        raw,image,rows,H,stamp,tag_live,tag_age=snapshot
        folder=OUTPUT/("session_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        folder.mkdir(parents=True,exist_ok=False)
        save_image(folder/"original.png",raw)
        image.save(folder/"display.png")
        with (folder/"cards.csv").open("w",encoding="utf-8-sig",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=FIELDS)
            writer.writeheader()
            for row in rows:
                rec={key:row.get(key,"") for key in FIELDS}
                x,y=board_to_frame(float(row["center_x_mm"]),float(row["center_y_mm"]),np.linalg.inv(H))
                rec["center_x_px"]=round(x,2);rec["center_y_px"]=round(y,2)
                writer.writerow(rec)
        with (folder/"board.json").open("w",encoding="utf-8") as f:
            json.dump(dict(tag_ids={"top_left":0,"top_right":1,"bottom_left":2,"bottom_right":3},
                           reference_spacing_mm=[self.width_mm,self.height_mm],
                           calibration_reference=self.reference,
                           homography_px_to_mm=H.tolist(),captured_monotonic=stamp,
                           calibration_locked=tag_live,calibration_age_sec=tag_age,
                           model=str(self.model_path),confidence=self.threshold,
                           yolo_interval_sec=self.interval,remember_ttl_sec=self.ttl,
                           disclaimer="A cached homography is invalid if camera or board moved; memory rows are not verified card presence"),
                      f,ensure_ascii=False,indent=2)
        self.status.set(f"保存しました：{folder}")

    def close(self):
        if self.running or (self.worker_camera and self.worker_camera.is_alive()) or (self.worker_yolo and self.worker_yolo.is_alive()):
            self.stop_event.set()
            self.after(150,self.close)
        else:self.destroy()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,default=MODEL)
    parser.add_argument("--camera-index",type=int,default=0)
    parser.add_argument("--imgsz",type=int,default=960)
    args=parser.parse_args()
    if args.imgsz<32:parser.error("imgsz must be >=32")
    App(args).mainloop()


if __name__=="__main__":
    main()

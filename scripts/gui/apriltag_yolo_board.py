"""AprilTag + YOLO100 first-scan calibration for Toshiba Teli cameras.

Tag arrangement (as used in December 8 photograph):
  ID0 TOP LEFT, ID1 TOP RIGHT, ID2 BOTTOM LEFT, ID3 BOTTOM RIGHT.
The four *centers* must be a physical rectangle in the card plane.
The user supplies measured 0->1 horizontal and 0->2 vertical distances (mm).

Camera/tag tracking runs continuously on one worker thread; one YOLO inference is
triggered by the 'Recognize cards once' button and freezes the annotated result.
Press 'Return to live' before recognizing again. Saved image and predictions use
the SAME raw camera frame and homography (no cross-frame mixing).
No claim of 200 FPS: AprilTag and YOLO processing times are measured separately.

Usage:
  uv run --no-sync python scripts/gui/apriltag_yolo_board.py
  uv run --no-sync python scripts/gui/apriltag_yolo_board.py --model runs/karuta100/trial_rgb_b32_960/weights/best.pt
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
from tkinter import ttk, messagebox

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageTk

SCRIPTS=Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from gui.capture_karuta_video import TeliCamera
from gui.apriltag_board_calibration import detect, make_detector, decorate
from inference.predict_green20 import RuntimePreprocessPredictor, select_font
from inference.predict_karuta100 import read_mapping, COLOR_NAMES, BORDER
from inference.prediction_filter import select_indices

ROOT=Path(__file__).resolve().parents[2]
DEFAULT_MODEL=ROOT/"runs/karuta100/trial_rgb_b32_960/weights/best.pt"
OUTPUT=ROOT/"runs/apriltag_yolo_board"
# The physical order in the user's photographed setup: TL, TR, BR, BL.
TAG_ORDER=(0,1,3,2)
PRED_FIELDS=["card_id","color","decision_prefix","confidence",
             "x0_px","y0_px","x1_px","y1_px","center_x_px","center_y_px",
             "center_x_mm","center_y_mm","inside_tag_rectangle"]


def board_transform(tags,width,height):
    """Returns homography px->mm, inverse mm->px, or (None, None)."""
    if not all(k in tags for k in TAG_ORDER):
        return None,None
    points=np.float32([tags[k].mean(axis=0) for k in TAG_ORDER])
    destination=np.float32([(0,0),(width,0),(width,height),(0,height)])
    area=abs(float(cv2.contourArea(points)))
    if area<100:
        return None,None
    H=cv2.getPerspectiveTransform(points,destination)
    if not np.isfinite(H).all() or abs(float(np.linalg.det(H)))<1e-10:
        return None,None
    inv=np.linalg.inv(H)
    return H,inv


def detect_cards(frame,model,mapping,H,imgsz,conf,timing=None):
    """One synchronous YOLO call, run ONLY in camera worker thread."""
    import time
    tick=time.perf_counter()
    RuntimePreprocessPredictor.MODE="rgb"
    result=model.predict(source=frame,device="0",imgsz=imgsz,conf=conf,max_det=100,
                         predictor=RuntimePreprocessPredictor,verbose=False)[0]
    predict_ms=(time.perf_counter()-tick)*1000
    tick=time.perf_counter()
    boxes=list(result.boxes) if result.boxes is not None else []
    coords=[tuple(float(v) for v in box.xyxy[0].tolist()) for box in boxes]
    scores=[float(box.conf.item()) for box in boxes]
    keep=select_indices(coords,scores,max_cards=20,iou_threshold=.55,coverage_threshold=.80)
    filter_ms=(time.perf_counter()-tick)*1000
    tick=time.perf_counter()
    result_rows=[]
    for idx in keep:
        x0,y0,x1,y1=coords[idx]
        box=boxes[idx]
        card=int(box.cls.item())+1
        if card not in mapping:
            raise ValueError(f"Unexpected card class ID {card}")
        color,prefix=mapping[card]
        px=(x0+x1)/2
        py=(y0+y1)/2
        mm=cv2.perspectiveTransform(np.float32([[[px,py]]]),H)[0,0]
        result_rows.append({
            "card_id":f"{card:03d}","color":COLOR_NAMES[color],
            "decision_prefix":prefix,"confidence":round(scores[idx],5),
            "x0_px":round(x0,2),"y0_px":round(y0,2),
            "x1_px":round(x1,2),"y1_px":round(y1,2),
            "center_x_px":round(px,2),"center_y_px":round(py,2),
            "center_x_mm":round(float(mm[0]),2),
            "center_y_mm":round(float(mm[1]),2),
            "inside_tag_rectangle":None,
        })
    if timing is not None:
        timing.update({k+'_ms':float(result.speed[k]) for k in ('preprocess','inference','postprocess')})
        timing['yolo_total_ms']=sum(timing[k+'_ms'] for k in ('preprocess','inference','postprocess'))
        timing.update(predict_call_ms=predict_ms,card_filter_ms=filter_ms,coordinate_rows_ms=(time.perf_counter()-tick)*1000)
    return result_rows,len(boxes)


def annotate_cards(tagged,rows,mapping,width,height):
    img=Image.fromarray(cv2.cvtColor(tagged,cv2.COLOR_BGR2RGB))
    draw=ImageDraw.Draw(img)
    font=select_font(23)
    for row in rows:
        color,_prefix=mapping[int(row["card_id"])]
        x0,y0,x1,y1=(row[k] for k in ("x0_px","y0_px","x1_px","y1_px"))
        rgb=BORDER[color]
        draw.rectangle((x0,y0,x1,y1),outline=(0,0,0),width=5)
        draw.rectangle((x0,y0,x1,y1),outline=rgb,width=3)
        cx,cy=row["center_x_px"],row["center_y_px"]
        rad=4
        draw.ellipse((cx-rad,cy-rad,cx+rad,cy+rad),fill=(255,70,30))
        label=(f'{row["card_id"]} {row["decision_prefix"]} '
               f'{float(row["confidence"]):.0%} '
               f'({row["center_x_mm"]:.0f},{row["center_y_mm"]:.0f})mm')
        tx=max(0,int(x0))
        ty=max(0,int(y0)-30)
        if font:
            bounds=draw.textbbox((tx,ty),label,font=font)
            draw.rectangle((bounds[0]-3,bounds[1]-2,bounds[2]+3,bounds[3]+2),fill=(0,0,0))
            draw.text((tx,ty),label,fill=(255,255,255),font=font)
    return img


def nonblocking_put(events,item):
    """Keep the UI responsive even if camera data arrives faster than Tk paints."""
    for _ in range(3):
        try:
            events.put_nowait(item)
            return
        except queue.Full:
            try:events.get_nowait()
            except queue.Empty:pass


class BoardApp(tk.Tk):
    def __init__(self,args):
        super().__init__()
        self.title("AprilTag × YOLO100｜札の初期位置・盤面座標認識")
        self.geometry("1460x920")
        self.minsize(1040,700)
        self.args=args
        self.model_path=(args.model if args.model.is_absolute() else ROOT/args.model).resolve()
        self.mapping=read_mapping()
        self.events=queue.Queue(maxsize=2)
        # Critical one-shot results must not be discarded by incoming preview frames.
        self.control_events=queue.Queue()
        self.request_scan=threading.Event()
        self.stop_event=threading.Event()
        self.worker=None
        self.frozen=None
        self.last_display=None
        self.photo=None
        self.width_var=tk.StringVar(value="365")
        self.height_var=tk.StringVar(value="335")
        self.conf_var=tk.StringVar(value="25%")
        self.status=tk.StringVar(value="Tag 0=左上、1=右上、2=左下、3=右下。横幅・縦幅は実測値(mm)を入力。")
        self.stats=tk.StringVar(value="AprilTag —/4 | 札 —枚 | FPS —")
        self._ui()
        self.after(100,self._poll)
        self.protocol("WM_DELETE_WINDOW",self._close)

    def _ui(self):
        main=ttk.Frame(self,padding=10)
        main.pack(fill="both",expand=True)
        ttk.Label(main,text="AprilTag × YOLO100｜札の初期位置認識",
                  font=("Yu Gothic UI",20,"bold")).pack(anchor="w")
        ttk.Label(main,text="ID0 左上・ID1 右上・ID2 左下・ID3 右下 / 札とタグは同一平面",
                  foreground="#24669b").pack(anchor="w",pady=(0,8))
        settings=ttk.Frame(main)
        settings.pack(fill="x")
        ttk.Label(settings,text="タグ中心間 横幅(mm)").pack(side="left")
        ttk.Entry(settings,width=8,textvariable=self.width_var).pack(side="left",padx=5)
        ttk.Label(settings,text="縦幅(mm)").pack(side="left",padx=(8,0))
        ttk.Entry(settings,width=8,textvariable=self.height_var).pack(side="left",padx=5)
        ttk.Label(settings,text="信頼度").pack(side="left",padx=(12,0))
        ttk.Combobox(settings,textvariable=self.conf_var,values=("25%","50%"),
                     state="readonly",width=7).pack(side="left",padx=5)
        ttk.Label(settings,text=f"imgsz={self.args.imgsz} / RGB平滑化").pack(side="left",padx=8)
        opts=ttk.Frame(main)
        opts.pack(fill="x",pady=7)
        self.start_btn=ttk.Button(opts,text="カメラ接続・AprilTag追跡開始",command=self.start)
        self.start_btn.pack(side="left")
        self.stop_btn=ttk.Button(opts,text="停止",command=self.stop,state="disabled")
        self.stop_btn.pack(side="left",padx=5)
        self.scan_btn=ttk.Button(opts,text="YOLOで札を一括認識",command=self.scan,state="disabled")
        self.scan_btn.pack(side="left",padx=12)
        self.resume_btn=ttk.Button(opts,text="ライブ表示に戻す",command=self.resume,state="disabled")
        self.resume_btn.pack(side="left")
        self.save_btn=ttk.Button(opts,text="認識結果・座標を保存",command=self.save,state="disabled")
        self.save_btn.pack(side="right")
        content=ttk.Panedwindow(main,orient="horizontal")
        content.pack(fill="both",expand=True)
        left=ttk.Frame(content)
        right=ttk.Frame(content)
        content.add(left,weight=7)
        content.add(right,weight=3)
        self.viewer=ttk.Label(left,text="4つのタグを画角に収めてください",anchor="center",relief="groove")
        self.viewer.pack(fill="both",expand=True)
        ttk.Label(right,text="認識札一覧（画像座標・盤面座標）",
                  font=("Yu Gothic UI",13,"bold")).pack(anchor="w",padx=8,pady=4)
        cols=("card","prefix","conf","pixel","mm")
        self.list=ttk.Treeview(right,columns=cols,show="headings")
        for key,label,width in (
            ("card","札番号",58),("prefix","決まり字",94),
            ("conf","信頼度",60),("pixel","中心px",105),("mm","中心mm",120)
        ):
            self.list.heading(key,text=label)
            self.list.column(key,width=width,anchor="center",stretch=False)
        self.list.pack(fill="both",expand=True,padx=4)
        sc=ttk.Scrollbar(right,orient="vertical",command=self.list.yview)
        sc.pack(side="right",fill="y")
        self.list.configure(yscrollcommand=sc.set)
        ttk.Label(main,textvariable=self.stats,font=("Yu Gothic UI",13,"bold")).pack(anchor="w",pady=(6,3))
        ttk.Label(main,textvariable=self.status,foreground="#41637e",wraplength=1300).pack(anchor="w")

    def _dimensions(self):
        try:width=float(self.width_var.get());height=float(self.height_var.get())
        except ValueError as exc:raise ValueError("タグ中心間の横幅・縦幅を数字(mm)で入力してください") from exc
        if not (0<width<10000 and 0<height<10000):
            raise ValueError("タグ中心間の距離は0より大きくしてください")
        return width,height

    def start(self):
        if self.worker and self.worker.is_alive():
            return
        try:
            self.width,self.height=self._dimensions()
            make_detector()
            if not self.model_path.is_file():
                raise ValueError(f"モデルが見つかりません:\n{self.model_path}")
        except (ValueError,RuntimeError,AttributeError) as exc:
            messagebox.showerror("設定エラー",str(exc))
            return
        self.stop_event.clear()
        self.request_scan.clear()
        self.frozen=None
        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.scan_btn.configure(state="disabled")
        self.resume_btn.configure(state="disabled")
        self.save_btn.configure(state="disabled")
        self.status.set("カメラ接続中…")
        self.worker=threading.Thread(target=self._loop,daemon=True)
        self.worker.start()

    def _loop(self):
        camera=None
        try:
            detector=make_detector()
            camera=TeliCamera(self.args.camera_index)
            model=None  # Load YOLO only when first requested.
            previous=time.perf_counter()
            fps=0
            while not self.stop_event.is_set():
                frame=camera.read()
                tags=detect(frame,detector)
                H,inv=board_transform(tags,self.width,self.height)
                tagged=decorate(frame,tags,inv,self.width,self.height,show_grid=False)
                # Important: the Apriltag IDs 2/3 differ from the older
                # calibration utility. board_transform uses physical screenshot.
                now=time.perf_counter()
                instant=1/max(now-previous,1e-6)
                fps=instant if not fps else 0.75*fps+0.25*instant
                previous=now
                if self.request_scan.is_set():
                    self.request_scan.clear()
                    if H is None:
                        self.control_events.put(("notice","四隅のタグが4/4検出されていません"))
                    else:
                        try:
                            if model is None:
                                from ultralytics import YOLO
                                model=YOLO(str(self.model_path))
                                if len(model.names)!=100:
                                    raise ValueError(f"モデルが100クラスではありません: {len(model.names)}")
                            t0=time.perf_counter()
                            threshold=self.threshold
                            cards,raw=detect_cards(frame,model,self.mapping,H,self.args.imgsz,threshold)
                            for card in cards:
                                card["inside_tag_rectangle"]=(
                                    0<=card["center_x_mm"]<=self.width and
                                    0<=card["center_y_mm"]<=self.height)
                            annotated=annotate_cards(tagged,cards,self.mapping,self.width,self.height)
                            snapshot=dict(raw=frame.copy(),image=annotated,
                                          tags={k:v.copy() for k,v in tags.items()},
                                          matrix=H.copy(),inverse=inv.copy(),
                                          cards=cards,raw_detections=raw,threshold=threshold,
                                          yolo_ms=round((time.perf_counter()-t0)*1000,1),
                                          captured=datetime.now().astimezone().isoformat(timespec="seconds"))
                            self.control_events.put(("scan",snapshot))
                        except Exception as exc:
                            nonblocking_put(self.events,("notice",f"YOLOの実行に失敗: {exc}"))
                # Small live display; only the scan event holds full data.
                h,w=tagged.shape[:2]
                scale=min(1.,840/w,660/h)
                if scale<1:
                    tagged=cv2.resize(tagged,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA)
                nonblocking_put(self.events,("frame",tagged,len(tags),fps,H is not None))
        except Exception as exc:
            self.control_events.put(("error",f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=2)}"))
        finally:
            if camera:
                try:camera.close()
                except Exception:pass
            self.control_events.put(("stopped",))

    def scan(self):
        if self.frozen is not None:
            messagebox.showinfo("確認","ライブ表示に戻してから再認識してください")
            return
        try:
            self.width,self.height=self._dimensions()
        except ValueError as exc:
            messagebox.showerror("入力エラー",str(exc))
            return
        self.threshold=0.5 if self.conf_var.get()=="50%" else 0.25
        self.request_scan.set()
        self.scan_btn.configure(state="disabled")
        self.status.set("次のAprilTag検出フレームでYOLO認識を実行します…")

    def _show(self,pil_image):
        w=max(1,self.viewer.winfo_width()-12)
        h=max(1,self.viewer.winfo_height()-12)
        display=pil_image.copy()
        display.thumbnail((w,h),Image.Resampling.LANCZOS)
        self.photo=ImageTk.PhotoImage(display)
        self.viewer.configure(image=self.photo,text="")

    def _poll(self):
        frame=None
        notices=[]
        # Bounded poll avoids Tk starvation at high camera FPS.
        for _ in range(4):
            try:event=self.events.get_nowait()
            except queue.Empty:break
            if event[0]=="frame":frame=event
            else:notices.append(event)
        while True:
            try:notices.append(self.control_events.get_nowait())
            except queue.Empty:break
        for event in notices:
            kind=event[0]
            if kind=="scan":
                self.frozen=event[1]
                for item in self.list.get_children():self.list.delete(item)
                for rec in sorted(self.frozen["cards"],key=lambda r:int(r["card_id"])):
                    self.list.insert("","end",values=(
                        rec["card_id"],rec["decision_prefix"],
                        f'{float(rec["confidence"]):.0%}',
                        f'({rec["center_x_px"]:.0f},{rec["center_y_px"]:.0f})',
                        f'({rec["center_x_mm"]:.1f},{rec["center_y_mm"]:.1f})'))
                self._show(self.frozen["image"])
                self.scan_btn.configure(state="disabled")
                self.resume_btn.configure(state="normal")
                self.save_btn.configure(state="normal")
                self.stats.set(
                    f'YOLO {len(self.frozen["cards"])}枚（候補 {self.frozen["raw_detections"]}）'
                    f' ｜ YOLO+描画 {self.frozen["yolo_ms"]:.0f} ms'
                    f' ｜ タグ4/4 ｜ 信頼度 {self.frozen["threshold"]:.0%}')
                self.status.set("認識結果を固定表示中。結果を保存するか、ライブ表示へ戻せます。")
            elif kind=="notice":
                self.status.set(event[1])
                if self.frozen is None:self.scan_btn.configure(state="normal")
            elif kind=="error":
                self.status.set(event[1])
                messagebox.showerror("カメラ／YOLOエラー",event[1])
            elif kind=="stopped":
                self.start_btn.configure(state="normal")
                self.stop_btn.configure(state="disabled")
                self.scan_btn.configure(state="disabled")
        if frame is not None and self.frozen is None:
            _,image,count,fps,ready=frame
            self._show(Image.fromarray(cv2.cvtColor(image,cv2.COLOR_BGR2RGB)))
            self.scan_btn.configure(state="normal" if ready else "disabled")
            self.stats.set(f"AprilTag {count}/4 | 盤面座標 {'取得成功' if ready else '未取得'} | 処理FPS {fps:.1f}")
        if self.winfo_exists():self.after(100,self._poll)

    def resume(self):
        self.frozen=None
        self.resume_btn.configure(state="disabled")
        self.save_btn.configure(state="disabled")
        self.status.set("ライブ表示へ戻りました。札を一括認識できます。")

    def save(self):
        if self.frozen is None:
            messagebox.showwarning("保存できません","先に札を認識してください")
            return
        s=self.frozen
        OUTPUT.mkdir(parents=True,exist_ok=True)
        name=datetime.now().astimezone().strftime("board_%Y%m%d_%H%M%S_%f")
        folder=OUTPUT/name
        folder.mkdir(exist_ok=False)
        ok,encoded=cv2.imencode(".png",s["raw"])
        if not ok:raise RuntimeError("元画像のPNGエンコードに失敗")
        encoded.tofile(str(folder/"original.png"))
        s["image"].save(folder/"apriltag_yolo_detected.png")
        with (folder/"cards.csv").open("w",encoding="utf-8-sig",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=PRED_FIELDS)
            writer.writeheader()
            writer.writerows(s["cards"])
        payload={
            "created_at":s["captured"],
            "model":str(self.model_path),
            "input_filter":"rgb_3x3_mean",
            "imgsz":self.args.imgsz,
            "confidence_threshold":s["threshold"],
            "tag_family":"tag36h11",
            "tag_position_ids":{"top_left":0,"top_right":1,"bottom_right":3,"bottom_left":2},
            "tag_centers_mm":{"0":[0,0],"1":[self.width,0],
                              "3":[self.width,self.height],"2":[0,self.height]},
            "tag_centers_px":{str(k):list(map(float,v.mean(axis=0)))
                              for k,v in s["tags"].items()},
            "tag_corners_px":{str(k):v.tolist() for k,v in s["tags"].items()},
            "width_mm":self.width,"height_mm":self.height,
            "homography_px_to_mm":s["matrix"].tolist(),
            "homography_mm_to_px":s["inverse"].tolist(),
            "image_size_px":[int(s["raw"].shape[1]),int(s["raw"].shape[0])],
            "detected_cards":len(s["cards"]),
            "raw_detections":s["raw_detections"],
            "yolo_processing_ms":s["yolo_ms"],
            "notes":["Card centers are centers of YOLO bounding boxes.",
                     "No camera lens distortion correction.",
                     "These are initial positions, not a 200 FPS tracker.",
                     "The 5x4 equal-split guide is not actual card geometry."]}
        with (folder/"board.json").open("w",encoding="utf-8") as f:
            json.dump(payload,f,ensure_ascii=False,indent=2)
        self.status.set(f"保存しました：{folder}")
        messagebox.showinfo("保存完了",
                            f"認識札 {len(s['cards'])}枚\n{folder}\n\ncards.csv / board.json / PNG 2枚")

    def stop(self):
        if self.worker and self.worker.is_alive():
            self.stop_event.set()
            self.stop_btn.configure(state="disabled")
            self.scan_btn.configure(state="disabled")
            self.status.set("カメラを停止しています…")

    def _close(self):
        if self.worker and self.worker.is_alive():
            self.stop_event.set()
            self.after(150,self._close)
        else:self.destroy()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,default=DEFAULT_MODEL)
    parser.add_argument("--camera-index",type=int,default=0)
    parser.add_argument("--imgsz",type=int,default=960)
    args=parser.parse_args()
    if args.imgsz<32 or args.camera_index<0:
        parser.error("Invalid imgsz/camera index")
    BoardApp(args).mainloop()


if __name__=="__main__":
    main()

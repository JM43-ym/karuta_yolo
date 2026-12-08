"""AprilTag board coordinate calibration GUI for Toshiba Teli BU160MCF.

Print tag36h11 ID 0/1/2/3 and place their centers at:
 ID 0 = (0,0) top-left; ID 1 = (W,0) top-right;
 ID 3 = (W,H) bottom-right; ID 2 = (0,H) bottom-left.
Measure physical center-to-center width W and height H in millimeters.
A projective homography maps raw camera pixels to the measured board plane.
The guide grid is a normalized 5x4 diagram between tag centers, NOT the
positions of physical cards unless the layout is calibrated separately.

Launch:
  uv run --no-sync python scripts/gui/apriltag_board_calibration.py

Requirements: pytelicam/TeliCamSDK and OpenCV with cv2.aruco AprilTag support.
No YOLO weights are needed. Camera SDK and tag detection use a worker thread;
Tk display and save operations remain on the GUI thread.
"""
from __future__ import annotations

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
from PIL import Image, ImageTk

SCRIPTS=Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0,str(SCRIPTS))
from gui.capture_karuta_video import TeliCamera

ROOT=Path(__file__).resolve().parents[2]
OUTPUT=ROOT/"runs/apriltag_board"
CORNER_IDS=(0,1,3,2)   # TL, TR, BR, BL; matches the printed layout in use


def make_detector():
    if not hasattr(cv2,"aruco") or not hasattr(cv2.aruco,"DICT_APRILTAG_36h11"):
        raise RuntimeError(
            "このOpenCVにはAprilTag認識機能がありません (cv2.aruco)。"
            " OpenCVのaruco対応版が必要です。"
        )
    dictionary=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    if hasattr(cv2.aruco,"ArucoDetector"):
        params=cv2.aruco.DetectorParameters()
        return cv2.aruco.ArucoDetector(dictionary,params)
    return dictionary


def detect(frame,detector):
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    if hasattr(detector,"detectMarkers"):
        corners,ids,_=detector.detectMarkers(gray)
    else:
        corners,ids,_=cv2.aruco.detectMarkers(gray,detector)
    output={}
    if ids is not None:
        for box,idv in zip(corners,ids.flatten()):
            key=int(idv)
            if key in CORNER_IDS:
                output[key]=np.asarray(box[0],dtype=np.float32)
    return output


def homography(detected,width_mm,height_mm):
    if not all(i in detected for i in CORNER_IDS):
        return None,None
    centers=np.float32([detected[i].mean(axis=0) for i in CORNER_IDS])
    destination=np.float32([[0,0],[width_mm,0],[width_mm,height_mm],[0,height_mm]])
    matrix=cv2.getPerspectiveTransform(centers,destination)
    if not np.isfinite(matrix).all() or abs(float(np.linalg.det(matrix)))<1e-10:
        return None,None
    inverse=np.linalg.inv(matrix)
    return matrix,inverse


def pixels_from_mm(points,inverse):
    values=np.array(points,dtype=np.float32).reshape(-1,1,2)
    return cv2.perspectiveTransform(values,inverse).reshape(-1,2)


def decorate(frame,detected,inverse,width_mm,height_mm,show_grid=True):
    view=frame.copy()
    for idn,corner in detected.items():
        pts=np.rint(corner).astype(np.int32)
        cv2.polylines(view,[pts],True,(60,225,120),3,cv2.LINE_AA)
        p=np.rint(corner.mean(axis=0)).astype(int)
        cv2.circle(view,tuple(p),6,(10,10,255),-1,cv2.LINE_AA)
        cv2.putText(view,f"ID {idn}",tuple(p+np.array([8,-9])),
                    cv2.FONT_HERSHEY_SIMPLEX,0.85,(10,240,250),2,cv2.LINE_AA)
    if inverse is not None:
        # Dashed-style grid only illustrates partition of the measured rectangle.
        if show_grid:
            for column in range(5):
                x=width_mm*column/4
                ends=pixels_from_mm([(x,0),(x,height_mm)],inverse)
                cv2.line(view,tuple(np.rint(ends[0]).astype(int)),
                         tuple(np.rint(ends[1]).astype(int)),(255,190,40),2,cv2.LINE_AA)
            for row in range(6):
                y=height_mm*row/5
                ends=pixels_from_mm([(0,y),(width_mm,y)],inverse)
                cv2.line(view,tuple(np.rint(ends[0]).astype(int)),
                         tuple(np.rint(ends[1]).astype(int)),(255,190,40),2,cv2.LINE_AA)
    return view


class CalibrationApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("AprilTag 4隅｜盤面座標キャリブレーション（BU160MCF）")
        self.geometry("1260x890")
        self.minsize(960,700)
        self.worker=None
        self.stop_event=threading.Event()
        # Only the latest frame is useful for a live preview.
        self.messages=queue.Queue(maxsize=2)
        self.photo=None
        self.latest=None
        self.width_var=tk.StringVar(value="")
        self.height_var=tk.StringVar(value="")
        self.camera_var=tk.StringVar(value="0")
        self.grid_var=tk.BooleanVar(value=True)
        self.grid_enabled=True
        self.grid_var.trace_add("write",lambda *_:setattr(self,"grid_enabled",self.grid_var.get()))
        self.status_var=tk.StringVar(value="カメラ接続前。タグ中心間の横幅・縦幅を測定し、mmで入力してください。")
        self.fps_var=tk.StringVar(value="FPS —  | 検出 0/4  | 盤面座標 未取得")
        self.click_var=tk.StringVar(value="画面クリック：盤面座標を表示")
        self._ui()
        self.after(100,self._poll)
        self.protocol("WM_DELETE_WINDOW",self.close)

    def _ui(self):
        outside=ttk.Frame(self,padding=12);outside.pack(fill="both",expand=True)
        ttk.Label(outside,text="AprilTag｜盤面座標の認識",font=("Yu Gothic UI",19,"bold")).pack(anchor="w")
        ttk.Label(outside,text="ID0 左上・ID1 右上・ID2 左下・ID3 右下 ／ 同一平面・白余白を残して固定",
                  foreground="#335C83").pack(anchor="w",pady=(3,12))
        bar=ttk.Frame(outside);bar.pack(fill="x")
        ttk.Label(bar,text="カメラ番号").pack(side="left")
        ttk.Entry(bar,textvariable=self.camera_var,width=4).pack(side="left",padx=5)
        ttk.Label(bar,text="タグ中心間 横幅 (mm)").pack(side="left",padx=(15,4))
        ttk.Entry(bar,textvariable=self.width_var,width=9).pack(side="left")
        ttk.Label(bar,text="タグ中心間 縦幅 (mm)").pack(side="left",padx=(15,4))
        ttk.Entry(bar,textvariable=self.height_var,width=9).pack(side="left")
        ttk.Checkbutton(bar,text="5行4列の案内線",variable=self.grid_var).pack(side="left",padx=13)
        bar2=ttk.Frame(outside);bar2.pack(fill="x",pady=8)
        self.start_button=ttk.Button(bar2,text="カメラ接続・AprilTag認識開始",command=self.start)
        self.start_button.pack(side="left")
        self.stop_button=ttk.Button(bar2,text="停止",command=self.stop,state="disabled")
        self.stop_button.pack(side="left",padx=8)
        self.save_button=ttk.Button(bar2,text="盤面座標・画像を保存",command=self.save,state="disabled")
        self.save_button.pack(side="right")
        self.image_label=ttk.Label(outside,text="四隅のAprilTagをカメラ画面内に入れてください",
                                  anchor="center",relief="groove")
        self.image_label.pack(fill="both",expand=True,pady=(8,5))
        self.image_label.bind("<Button-1>",self.on_click)
        ttk.Label(outside,textvariable=self.fps_var,font=("Yu Gothic UI",13,"bold")).pack(anchor="w",pady=(5,2))
        ttk.Label(outside,textvariable=self.click_var,foreground="#286F9A").pack(anchor="w",pady=(1,4))
        ttk.Label(outside,textvariable=self.status_var,foreground="#485C6F",wraplength=1100).pack(anchor="w")

    def parse_dimensions(self):
        try:
            width=float(self.width_var.get())
            height=float(self.height_var.get())
            cam=int(self.camera_var.get())
        except ValueError as e:
            raise ValueError("横幅・縦幅(mm)とカメラ番号を数字で入力してください") from e
        if not (0<width<10000 and 0<height<10000 and cam>=0):
            raise ValueError("横幅・縦幅は正の値、カメラ番号は0以上にしてください")
        return width,height,cam

    def start(self):
        if self.worker is not None and self.worker.is_alive():
            return
        try:
            width,height,index=self.parse_dimensions()
            make_detector()
        except (ValueError,RuntimeError,AttributeError) as e:
            messagebox.showerror("設定を確認",str(e))
            return
        self.width_mm=width;self.height_mm=height;self.camera_index=index
        self.stop_event.clear()
        self.latest=None
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.save_button.configure(state="disabled")
        self.status_var.set("カメラとAprilTag検出器を起動しています...")
        self.worker=threading.Thread(target=self._loop,daemon=True)
        self.worker.start()

    def _loop(self):
        cam=None
        try:
            detector=make_detector()
            cam=TeliCamera(self.camera_index)
            fps=0.
            previous=time.perf_counter()
            while not self.stop_event.is_set():
                frame=cam.read()
                found=detect(frame,detector)
                matrix,inverse=homography(found,self.width_mm,self.height_mm)
                vis=decorate(frame,found,inverse,self.width_mm,self.height_mm,self.grid_enabled)
                now=time.perf_counter()
                current_fps=1/max(now-previous,1e-6)
                fps=.8*fps+.2*current_fps if fps else current_fps
                previous=now
                item=("frame",frame,vis,found,matrix,inverse,fps)
                try:
                    self.messages.put_nowait(item)
                except queue.Full:
                    try:self.messages.get_nowait()
                    except queue.Empty:pass
                    try:self.messages.put_nowait(item)
                    except queue.Full:pass
        except Exception as exc:
            self._post_control(("error",f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=2)}"))
        finally:
            if cam:
                try:
                    cam.close()
                except Exception:
                    pass
            self._post_control(("stopped",))

    def _post_control(self, item):
        """Never block the worker when the preview queue is full."""
        while True:
            try:
                self.messages.put_nowait(item)
                return
            except queue.Full:
                try:
                    self.messages.get_nowait()
                except queue.Empty:
                    return

    def _poll(self):
        """One preview per Tk tick; never drain a constantly refilling queue."""
        latest_frame=None
        controls=[]
        # Cap the work per GUI tick. A fast camera may never leave the queue empty.
        for _ in range(3):
            try:
                item=self.messages.get_nowait()
            except queue.Empty:
                break
            if item[0]=="frame":
                latest_frame=item
            else:
                controls.append(item)
        if latest_frame is not None:
            _,frame,vis,tags,matrix,inverse,fps=latest_frame
            self.latest=(frame,vis,tags,matrix,inverse)
            # Downscale in OpenCV first; avoid repeatedly processing full-resolution
            # images in Pillow / Tk, which can make Windows mark the UI unresponsive.
            maxw=max(1,self.image_label.winfo_width()-12)
            maxh=max(1,self.image_label.winfo_height()-12)
            fh,fw=vis.shape[:2]
            scale=min(maxw/fw,maxh/fh,1.0)
            dw=max(1,int(fw*scale))
            dh=max(1,int(fh*scale))
            preview=cv2.resize(vis,(dw,dh),interpolation=cv2.INTER_AREA) if scale<1 else vis
            self.display_size=(dw,dh)
            self.frame_size=(fw,fh)
            display=Image.fromarray(cv2.cvtColor(preview,cv2.COLOR_BGR2RGB))
            self.photo=ImageTk.PhotoImage(display)
            self.image_label.configure(image=self.photo,text="")
            count=len(tags)
            self.fps_var.set(
                f"実測処理FPS {fps:.1f}   |   AprilTag検出 {count}/4   |   "
                f"盤面座標 {'取得成功' if matrix is not None else '未取得'}")
            self.save_button.configure(state="normal" if matrix is not None else "disabled")
        for item in controls:
            if item[0]=="error":
                self.status_var.set(item[1])
                messagebox.showerror("カメラ・AprilTagエラー",item[1])
            elif item[0]=="stopped":
                self.start_button.configure(state="normal")
                self.stop_button.configure(state="disabled")
                self.save_button.configure(state="disabled")
        if self.winfo_exists():
            self.after(100,self._poll)

    def on_click(self,event):
        if self.latest is None or self.latest[3] is None:
            self.click_var.set("四隅4枚のタグを検出すると座標を確認できます")
            return
        # Label centers thumbnail within the available widget area.
        sw,sh=self.display_size
        ww,wh=self.image_label.winfo_width(),self.image_label.winfo_height()
        ox=(ww-sw)/2; oy=(wh-sh)/2
        dx=event.x-ox;dy=event.y-oy
        if not (0<=dx<sw and 0<=dy<sh):
            return
        fw,fh=self.frame_size
        pixel=np.array([[[dx*fw/sw,dy*fh/sh]]],dtype=np.float32)
        xy=cv2.perspectiveTransform(pixel,self.latest[3]).reshape(2)
        self.click_var.set(f"クリック座標：画像 ({pixel[0,0,0]:.0f},{pixel[0,0,1]:.0f}) px  →  盤面 ({xy[0]:.1f},{xy[1]:.1f}) mm")

    def save(self):
        if self.latest is None or self.latest[3] is None:
            messagebox.showwarning("タグ不足","AprilTagの4枚全てが見えたときに保存できます")
            return
        frame,vis,tags,matrix,inverse=self.latest
        OUTPUT.mkdir(parents=True,exist_ok=True)
        stamp=datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
        folder=OUTPUT/f"calibration_{stamp}"
        folder.mkdir(exist_ok=False)
        original=folder/"original.png"
        annotated=folder/"apriltag_detected.png"
        def write_png(path,image):
            ok,encoded=cv2.imencode(".png",image)
            if not ok:raise RuntimeError(f"PNG保存に失敗: {path}")
            encoded.tofile(str(path))
        write_png(original,frame)
        write_png(annotated,vis)
        payload={
            "datetime":datetime.now().astimezone().isoformat(timespec="seconds"),
            "marker_family":"tag36h11",
            "marker_ids":{"top_left":0,"top_right":1,"bottom_right":3,"bottom_left":2},
            "origin":"ID0 tag center", "x_axis":"toward ID1", "y_axis":"toward ID2",
            "unit":"mm","width_mm":self.width_mm,"height_mm":self.height_mm,
            "tag_centers_px":{str(i):list(map(float,tags[i].mean(axis=0))) for i in CORNER_IDS},
            "tag_corners_px":{str(i):tags[i].tolist() for i in CORNER_IDS},
            "image_width_px":int(frame.shape[1]),"image_height_px":int(frame.shape[0]),
            "homography_px_to_mm":matrix.tolist(),
            "homography_mm_to_px":inverse.tolist(),
            "guide_grid":"5 rows x 4 columns, normalized between tag centers; not physical card positions",
            "calibration_note":"Uncorrected lens distortion. For precise mm work use camera intrinsic calibration first.",
            "original_image":original.name,"annotated_image":annotated.name,
        }
        with (folder/"board_calibration.json").open("w",encoding="utf-8") as f:
            json.dump(payload,f,ensure_ascii=False,indent=2)
        self.status_var.set(f"保存完了：{folder}")
        messagebox.showinfo("保存しました",f"盤面座標・撮影画像を保存しました。\n{folder}")

    def stop(self):
        if self.worker is not None and self.worker.is_alive():
            self.stop_event.set()
            self.stop_button.configure(state="disabled")
            self.status_var.set("カメラを停止しています...")

    def close(self):
        if self.worker is not None and self.worker.is_alive():
            self.stop_event.set()
            self.after(150,self.close)
        else:
            self.destroy()


if __name__=="__main__":
    CalibrationApp().mainloop()

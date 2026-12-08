# AprilTag 4隅を用いた盤面座標の取得

## 印刷と配置
- 公式 `AprilRobotics/apriltag-imgs` の `tag36h11` ID 0, 1, 2, 3 を使用。
- A4 PDFを **100% / 実際のサイズ** で印刷（「用紙に合わせる」は無効）。
- 印刷後、各タグの黒い外枠の一辺が **40 mm** であることを定規で確認。
- 点線で切り取り、白い余白を残す。反射しない紙を平らな盤面に固定。
- **ID 0 左上、ID 1 右上、ID 2 左下、ID 3 右下**。各タグの中心が長方形になるように、同じ平面へ。
- **ID 0 → ID 1 のタグ中心間の実距離（横幅）** と **ID 0 → ID 2 のタグ中心間の実距離（縦幅）** を測定してGUIに入力。
- カメラ視野内に4枚のマーカーの全体（白余白を含む）が入る必要がある。

## 実行
まず別の撮影GUI・TeliViewerを終了。

```powershell
cd C:\Users\misak\Desktop\karuta_yolo
git pull
uv run --no-sync python -c "import cv2; print(cv2.__version__,hasattr(cv2,'aruco') and hasattr(cv2.aruco,'DICT_APRILTAG_36h11'))"
uv run --no-sync python scripts/gui/apriltag_board_calibration.py
```

OpenCVの確認結果が `True` でない場合は、AprilTag辞書対応のOpenCVが必要。すでにOpenCVを利用している環境で無断で別のOpenCVパッケージを重ねて導入しない。

## 画面操作
1. タグ中心間の横幅・縦幅を **mm** で入力。
2. カメラ番号 `0` を確認して「カメラ接続・AprilTag認識開始」。
3. AprilTag検出 `4/4` と「盤面座標 取得成功」を確認。
4. プレビューをクリックすると、画像上のピクセル位置→盤面の実座標(mm)を表示。
5. 「盤面座標・画像を保存」で `runs/apriltag_board/calibration_日時/` に出力。

出力：
- `original.png`: 元のカメラ画像。
- `apriltag_detected.png`: タグ枠・5行4列の案内線付き。
- `board_calibration.json`: タグ中心・タグ四隅、画像寸法、実寸(mm)、ピクセル→mmとmm→ピクセルのホモグラフィ行列。

## 注意
- 案内の5×4グリッドはタグ中心を結んだ四辺形を等分した**模式的な位置ガイド**であり、実際に置いた20枚の札の中心を自動取得するものではない。
- **実際の札位置の取得には**、YOLOまたは別の札検出手法との統合が必要。
- この実験ではカメラのレンズ歪みは補正しない。精密な実距離測定ではカメラキャリブレーションも検討。
- 座標の原点はID0の中心、XはID1方向、YはID2方向。正しいmm変換は4つのタグの中心が測定した長方形に対応することが前提。
- YOLOのFPSとAprilTag位置認識のFPSは独立した測定値。


## AprilTag × YOLO100：札の初期位置を一括取得

上記のAprilTagだけのプログラムとは独立した新しいGUIです。**カメラを同時に使わない**でください。

下側のタグ位置は実験写真に合わせて **ID2＝左下、ID3＝右下** としています。
印刷用PDFに記載された推奨配置と異なる場合も、実際のタグIDの位置を優先してください。タグIDは印刷物の番号を確認します。

モデルをロードするのはYOLO認識を指示した時だけです。
AprilTagでの盤面追跡と、YOLOによる札の一括認識は別の処理です。

### 起動

```powershell
cd C:\Users\misak\Desktop\karuta_yolo
git pull
uv run --no-sync python scripts/gui/apriltag_yolo_board.py
```

モデル既定値: `runs/karuta100/trial_rgb_b32_960/weights/best.pt`。
別のモデルには `--model <best.ptのパス>` を指定します。
同じ`imgsz=960`、RGB 3×3平均化、初期信頼度25%を使用します。

### 操作手順

1. タグ中心間の実測幅・高さをmmで設定（入力初期値365 / 335は実験写真の入力値を初期表示したもので、**設置を変更した場合は必ず実測し直す**）。
2. 「カメラ接続・AprilTag追跡開始」で4/4検出を確認。
3. 札20枚を配置したら「YOLOで札を一括認識」を1回押す。
4. 認識結果が固定表示される。札番号・決まり字・信頼度・札の中心(px/mm)を一覧で確認。
5. 「認識結果・座標を保存」でCSV、JSON、元画像と検出枠付き画像を保存。
6. 再認識するときは「ライブ表示に戻す」を押してから③を繰り返す。

出力先: `runs/apriltag_yolo_board/board_YYYYMMDD_HHMMSS_ffffff/`

- `original.png`: YOLO処理対象と同一フレームの元画像
- `apriltag_yolo_detected.png`: TagとYOLO検出結果（中心座標付き）
- `cards.csv`: 札番号・決まり字・信頼度・矩形・中心(px/mm)、タグ中心間領域内フラグ
- `board.json`: タグ中心、変換行列、距離、モデル、検出設定

**注意:** YOLOの検出枠中心を札中心の近似として使用します。実際の札の四隅や回転角度の精密認識ではありません。
20枚未満の検出結果もそのまま残します。見つからなかった札を自動補完しません。
mm座標の精度はタグの設置、中心間距離の測り方、レンズ歪み、検出誤差に依存します。
AprilTag追跡FPSとYOLO実行速度は同じものではなく、200 FPS動作を保証しません。


## AprilTag × YOLO100 連続監視（直近の推論結果で一時補完）

札の初期位置をボタンで一括認識する `apriltag_yolo_board.py` はそのまま残し、
**連続監視専用**の `scripts/gui/apriltag_yolo_live.py` を追加した。

```powershell
cd C:\Users\misak\Desktop\karuta_yolo
git pull
uv run --no-sync python scripts/gui/apriltag_yolo_live.py
```

起動前にTeliViewer、他の撮影・推論GUIをすべて終了すること。

- AprilTag（ID0左上、ID1右上、ID2左下、ID3右下）を常時検出し、盤面座標(mm)を算出する
- YOLOは別のスレッドで一定間隔（初期値0.5秒）に実行。モデルは既存 `best.pt`、`imgsz=960`、RGB 3x3平均化
- YOLO信頼度の初期値は25%、GUIで50%へ切り替え可能
- 「最新YOLO」の札は緑色、「前回補完（未確認）」の札はオレンジ色で表示
- 最新YOLOで未検出になった札でも、直近で見つけた札番号と盤面座標を短時間だけ記憶する（初期値1.5秒、GUIで変更可能）
- 期限切れで補完を削除する。AprilTagが4/4でなく盤面座標が取得できないときは札位置表示をしない
- 「今すぐYOLO再認識」「記憶をクリア」「現在の認識結果を保存」が可能
- 保存先は `runs/apriltag_yolo_live/session_日時/`。元画像、表示画像、`cards.csv`、`board.json`

**重要:** 「前回補完」は札が現在も盤面にあることを証明しない。取られた札や移動した札を期限内は古い位置で表示する場合がある。審判や自動打ち取り制御の判定に、そのまま使わない。追跡のための暫定GUIであり、200 FPS達成を保証するものでもない。カメラFPSとYOLO更新間隔を分けて評価する。

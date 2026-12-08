# AprilTag 4隅を用いた盤面座標の取得

## 印刷と配置
- 公式 `AprilRobotics/apriltag-imgs` の `tag36h11` ID 0, 1, 2, 3 を使用。
- A4 PDFを **100% / 実際のサイズ** で印刷（「用紙に合わせる」は無効）。
- 印刷後、各タグの黒い外枠の一辺が **40 mm** であることを定規で確認。
- 点線で切り取り、白い余白を残す。反射しない紙を平らな盤面に固定。
- **ID 0 左上、ID 1 右上、ID 2 右下、ID 3 左下**。各タグの中心が長方形になるように、同じ平面へ。
- **ID 0 → ID 1 のタグ中心間の実距離（横幅）** と **ID 0 → ID 3 のタグ中心間の実距離（縦幅）** を測定してGUIに入力。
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
- 座標の原点はID0の中心、XはID1方向、YはID3方向。正しいmm変換は4つのタグの中心が測定した長方形に対応することが前提。
- YOLOのFPSとAprilTag位置認識のFPSは独立した測定値。

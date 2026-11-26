# Models

Place local model artifacts here. Do not commit proprietary or large generated artifacts to source control.

Available detector artifact:

- `yolov8n.onnx` - YOLOv8 nano COCO detector, ONNX export
- `yolov8n.pt` - PyTorch source weights used for export
- `labels_vehicle.txt` - COCO 80-class label file

Missing artifact:

- `vehicle-color.engine` or an equivalent ONNX vehicle-color model
- `labels_color.txt`

The DeepStream detector config uses `onnx-file=/opt/vehicle-analytics/models/yolov8n.onnx`.
The secondary classifier is disabled until a valid color classifier and label file are supplied.

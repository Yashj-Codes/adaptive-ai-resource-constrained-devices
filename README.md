# Adaptive AI for Resource-Constrained Devices

This project provides a lightweight, adaptive CNN (MobileNet-like) in PyTorch, optimized for edge and resource-constrained devices. It features dynamic model scaling, quantization-aware training, and export to ONNX/TorchScript for deployment.

## Features
- Depthwise separable convolutions (MobileNet-like)
- Dynamic adjustment of model size and precision based on device resources
- Quantization-aware training (QAT) for efficient inference
- Adaptive batch size and gradient clipping
- Export to ONNX and TorchScript

## Usage

### 1. Install dependencies
```sh
pip install torch torchvision psutil
```

### 2. Train and export the model
```sh
python train_and_export.py
```

### 3. Model files
- `mobilenet_lite_torchscript.pt`: TorchScript model
- `mobilenet_lite.onnx`: ONNX model

## Files
- `mobilenet_lite.py`: Model and resource adaptation logic
- `train_and_export.py`: Training, QAT, evaluation, and export

## Customization
- Adjust dataset, model parameters, or export paths in `train_and_export.py`

## License
MIT

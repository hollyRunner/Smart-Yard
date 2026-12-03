from pathlib import Path
import urllib.request
import torch
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

models_dir = Path(r"C:\plates\models")
models_dir.mkdir(parents=True, exist_ok=True)

# 1. Загружаем лёгкую предобученную модель MobileNetV3-Small
weights = MobileNet_V3_Small_Weights.DEFAULT
model = mobilenet_v3_small(weights=weights)
model.eval()

# 2. Сохраняем список классов в labels.txt
categories = weights.meta["categories"]
(models_dir / "labels.txt").write_text("\n".join(categories), encoding="utf-8")

# 3. Экспортируем в ONNX под вход (1, 3, 224, 224)
dummy_input = torch.randn(1, 3, 224, 224)
onnx_path = models_dir / "vehicle_cls.onnx"
torch.onnx.export(
    model,
    dummy_input,
    str(onnx_path),
    input_names=["input"],
    output_names=["output"],
    opset_version=14,
)

print("Готово! Файлы сохранены в:", models_dir)

import nncf
import openvino as ov
import torch
import onnx
import numpy as np

model = onnx.load("Models/detr_resnet50_fp32.onnx")
# Use a DataLoader for your calibration data.
# This is an example, replace with your actual data.
calibration_data = [torch.rand(1, 3, 800, 800) for _ in range(10)]
def transform_fn(data_item):
    return {"input" : np.array(data_item) } #.numpy()
calibration_dataset = nncf.Dataset(calibration_data, transform_fn)
# Step 2: Run post-training quantization
quantized_model = nncf.quantize(model, calibration_dataset)
onnx.save_model(quantized_model, "quantized_onnx_model.onnx")

#ov_quantized_model = ov.convert_model(quantized_model, example_input=torch.rand(1, 3, 800, 800))
ov_model = ov.convert_model("quantized_onnx_model.onnx")
# Step 3: Export the quantized model to OpenVINO IR
ov.save_model(ov_model, "detr_resnet50_int8.xml")

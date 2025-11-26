#!/usr/bin/env python3
"""
YOLO PyTorch to TensorFlow Lite Converter
Conversion flow: PyTorch -> ONNX -> TensorFlow Lite
"""

import argparse
import os
import shutil
from pathlib import Path
import numpy as np
import tensorflow as tf
from ultralytics import YOLO

def parse_args():
    parser = argparse.ArgumentParser(description="Convert YOLO PyTorch model to TensorFlow Lite")
    parser.add_argument('--weights', type=str, default='weights.pt', help='PyTorch model weights path')
    parser.add_argument('--img-size', nargs='+', type=int, default=[640, 640], help='Image size for inference')
    parser.add_argument('--output', type=str, default='model_converted.tflite', help='Output TFLite model path')
    return parser.parse_args()

def pt_to_onnx(model, img_size, output_path='model.onnx'):
    """Convert PyTorch model to ONNX format"""
    print(f"\n[INFO] Converting PyTorch model to ONNX format...")

    # Export the model to ONNX format
    success = model.export(format="onnx", imgsz=img_size)

    if success:
        print(f"[SUCCESS] ONNX model saved to {success}")
        return success
    else:
        print(f"[ERROR] Failed to convert PyTorch model to ONNX")
        return None

def onnx_to_tflite(onnx_model_path, output_path='model.tflite'):
    """Convert ONNX model to TensorFlow Lite format using onnx2tf and TensorFlow Lite converter"""
    print(f"\n[INFO] Converting ONNX model to TensorFlow Lite format...")

    try:
        # Create a temporary directory for the TensorFlow model
        tf_model_dir = 'temp_tf_model'
        os.makedirs(tf_model_dir, exist_ok=True)

        # Use onnx2tf to convert ONNX to TensorFlow
        import subprocess
        cmd = [
            'onnx2tf',
            '-i', onnx_model_path,
            '-o', tf_model_dir,
            '--non_verbose'
        ]
        print(f"Running command: {' '.join(cmd)}")
        result = subprocess.run(cmd, capture_output=True, text=True)

        if result.returncode != 0:
            print(f"[ERROR] Failed to convert ONNX model to TensorFlow: {result.stderr}")
            return None

        # Find the saved model directory
        saved_model_dir = None
        for root, dirs, files in os.walk(tf_model_dir):
            if 'saved_model.pb' in files:
                saved_model_dir = root
                break

        if saved_model_dir is None:
            print(f"[ERROR] Could not find saved_model.pb in {tf_model_dir}")
            return None

        print(f"[INFO] TensorFlow model saved to {saved_model_dir}")

        # Convert TensorFlow model to TensorFlow Lite
        converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)
        converter.target_spec.supported_ops = [
            tf.lite.OpsSet.TFLITE_BUILTINS,
            tf.lite.OpsSet.SELECT_TF_OPS
        ]
        tflite_model = converter.convert()

        # Save the TensorFlow Lite model
        with open(output_path, 'wb') as f:
            f.write(tflite_model)

        # Clean up temporary directory
        shutil.rmtree(tf_model_dir, ignore_errors=True)

        print(f"[SUCCESS] TensorFlow Lite model saved to {output_path}")
        return output_path

    except Exception as e:
        print(f"[ERROR] Failed to convert ONNX model to TensorFlow Lite: {e}")
        return None

def verify_tflite_model(tflite_model_path):
    """Verify the TensorFlow Lite model by running inference"""
    print(f"\n[INFO] Verifying TensorFlow Lite model...")

    try:
        # Load the TFLite model
        interpreter = tf.lite.Interpreter(model_path=tflite_model_path)
        interpreter.allocate_tensors()

        # Get input and output tensors
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()

        # Print model details
        print(f"Input details: {input_details}")
        print(f"Output details: {output_details}")

        # Create a dummy input tensor
        input_shape = input_details[0]['shape']
        input_data = np.random.random(input_shape).astype(np.float32)

        # Set the input tensor
        interpreter.set_tensor(input_details[0]['index'], input_data)

        # Run inference
        interpreter.invoke()

        # Get the output tensor
        output_data = interpreter.get_tensor(output_details[0]['index'])

        print(f"[SUCCESS] TensorFlow Lite model verification successful")
        print(f"Output shape: {output_data.shape}")

        return True
    except Exception as e:
        print(f"[WARNING] Could not verify TFLite model: {e}")
        return False

def main():
    # Parse arguments
    args = parse_args()

    args.weights = "D:/Codefield/Python/PupilDetection/python-backend/stage1/runs/detector_v1_train2/weights/best.pt"

    # Load the YOLO model
    print(f"[INFO] Loading YOLO model from {args.weights}...")
    model = YOLO(args.weights)

    # Convert PyTorch to ONNX
    onnx_path = pt_to_onnx(model, args.img_size)
    if onnx_path is None:
        print("[ERROR] Failed to convert PyTorch model to ONNX")
        return

    # Convert ONNX to TensorFlow Lite
    tflite_path = onnx_to_tflite(onnx_path, args.output)
    if tflite_path is None:
        print("[ERROR] Failed to convert ONNX model to TensorFlow Lite")
        return

    # Verify the TensorFlow Lite model
    verify_tflite_model(tflite_path)

    print(f"\n[COMPLETE] Conversion process completed successfully!")
    print(f"PyTorch model: {args.weights}")
    print(f"ONNX model: {onnx_path}")
    print(f"TensorFlow Lite model: {tflite_path}")

if __name__ == "__main__":
    main()
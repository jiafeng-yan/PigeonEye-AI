//package com.pigeon.iris.ml;
//
//import android.content.Context;
//import android.content.res.AssetFileDescriptor;
//import android.graphics.Bitmap;
////import org.tensorflow.lite.Interpreter;
////import org.tensorflow.lite.support.common.ops.NormalizeOp;
////import org.tensorflow.lite.support.image.ImageProcessor;
////import org.tensorflow.lite.support.image.TensorImage;
////import org.tensorflow.lite.support.image.ops.ResizeOp;
////import org.tensorflow.lite.support.tensorbuffer.TensorBuffer;
//
//import java.io.FileInputStream;
//import java.io.IOException;
//import java.nio.ByteBuffer;
//import java.nio.channels.FileChannel;
//
//public class FeatureExtractor {
//    // 必须与 Python 导出时的文件名一致
//    private static final String MODEL_FILENAME = "recognizer_v1_fp16.tflite";
//
//    // ResNet 标准输入
//    private static final int INPUT_SIZE = 224;
//    // 输出向量维度 (我们在 Python 定义的是 128)
//    private static final int OUTPUT_SIZE = 128;
//
////    private Interpreter interpreter;
////    private ImageProcessor imageProcessor;
//
//    public FeatureExtractor(Context context) throws IOException {
//        Interpreter.Options options = new Interpreter.Options();
//        interpreter = new Interpreter(loadModelFile(context), options);
//
//        // 构建预处理流程：Resize -> Normalize
//        // ImageNet 标准均值和方差 (RGB通道)
//        // Mean: [0.485, 0.456, 0.406] * 255
//        // Std:  [0.229, 0.224, 0.225] * 255
//        imageProcessor = new ImageProcessor.Builder()
//                .add(new ResizeOp(INPUT_SIZE, INPUT_SIZE, ResizeOp.ResizeMethod.BILINEAR))
//                // NormalizeOp 接收 (mean, std)
//                // 注意：TFLite NormalizeOp 对所有通道应用相同的值，
//                // 如果需要对 RGB 应用不同值，需要更复杂的写法。
//                // 简化版：这里先用近似的均值 127.5，如果效果不好再精细化。
//                // 或者我们直接用 0-1 归一化 (如果你的 Python 代码里去掉了 transforms.Normalize)
//
//                // 方案 A: 简单归一化 (0-1) - 推荐先试这个，通常足够鲁棒
//                .add(new NormalizeOp(0f, 255f))
//
//                // 方案 B: 标准 ImageNet 归一化 (如果 A 效果很差再用)
//                // .add(new NormalizeOp(new float[]{123.675f, 116.28f, 103.53f}, new float[]{58.395f, 57.12f, 57.375f}))
//                .build();
//    }
//
//    private ByteBuffer loadModelFile(Context context) throws IOException {
//        AssetFileDescriptor fileDescriptor = context.getAssets().openFd(MODEL_FILENAME);
//        FileInputStream inputStream = new FileInputStream(fileDescriptor.getFileDescriptor());
//        FileChannel fileChannel = inputStream.getChannel();
//        long startOffset = fileDescriptor.getStartOffset();
//        long declaredLength = fileDescriptor.getDeclaredLength();
//        return fileChannel.map(FileChannel.MapMode.READ_ONLY, startOffset, declaredLength);
//    }
//
//    public float[] extract(Bitmap bitmap) {
//        // 1. 预处理
//        TensorImage tensorImage = new TensorImage(org.tensorflow.lite.DataType.FLOAT32);
//        tensorImage.load(bitmap);
//        tensorImage = imageProcessor.process(tensorImage);
//
//        // 2. 准备输出
//        TensorBuffer outputBuffer = TensorBuffer.createFixedSize(new int[]{1, OUTPUT_SIZE}, org.tensorflow.lite.DataType.FLOAT32);
//
//        // 3. 推理
//        interpreter.run(tensorImage.getBuffer(), outputBuffer.getBuffer());
//
//        // 4. 返回向量
//        return outputBuffer.getFloatArray();
//    }
//}
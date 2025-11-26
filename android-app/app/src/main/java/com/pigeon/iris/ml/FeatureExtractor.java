package com.pigeon.iris.ml;

import android.content.Context;
import android.graphics.Bitmap;
import android.util.Log;
import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;
import java.io.ByteArrayOutputStream;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.util.Collections;
import java.util.HashMap;
import java.util.Map;

public class FeatureExtractor {
    private static final String TAG = "FeatureExtractor";
    // 确保你把 Stage 2 的模型命名为这个，并放入 assets
    private static final String MODEL_FILENAME = "recognizer.onnx"; 
    private static final int INPUT_SIZE = 224; 
    
    // ImageNet 标准均值和方差
    private static final float[] MEAN = {0.485f, 0.456f, 0.406f};
    private static final float[] STD = {0.229f, 0.224f, 0.225f};

    private OrtEnvironment env;
    private OrtSession session;

    public FeatureExtractor(Context context) throws Exception {
        env = OrtEnvironment.getEnvironment();
        byte[] modelArray = readAssetFile(context, MODEL_FILENAME);
        session = env.createSession(modelArray, new OrtSession.SessionOptions());
        Log.d(TAG, "Recognizer Model loaded");
    }

    public float[] extract(Bitmap bitmap) {
        if (session == null) return new float[0];

        try {
            // 1. 预处理 (Resize + Normalize)
            FloatBuffer inputBuffer = preprocess(bitmap);

            // 2. 创建 Tensor [1, 3, 224, 224]
            long[] shape = new long[]{1, 3, INPUT_SIZE, INPUT_SIZE};
            OnnxTensor inputTensor = OnnxTensor.createTensor(env, inputBuffer, shape);

            // 3. 推理
            String inputName = session.getInputNames().iterator().next();
            Map<String, OnnxTensor> container = new HashMap<>();
            container.put(inputName, inputTensor);

            OrtSession.Result result = session.run(container);

            // 4. 获取输出向量
            // 假设输出形状是 [1, 128]
            float[][] output = (float[][]) result.get(0).getValue();
            
            inputTensor.close();
            result.close();
            
            return output[0]; // 返回 128维 向量

        } catch (Exception e) {
            Log.e(TAG, "Extraction failed", e);
            return new float[0]; // 失败返回空向量
        }
    }

    private FloatBuffer preprocess(Bitmap bitmap) {
        // A. Resize 到 224x224
        Bitmap resizedBitmap = bitmap;
        if (bitmap.getWidth() != INPUT_SIZE || bitmap.getHeight() != INPUT_SIZE) {
            resizedBitmap = Bitmap.createScaledBitmap(bitmap, INPUT_SIZE, INPUT_SIZE, true);
        }

        int[] pixels = new int[INPUT_SIZE * INPUT_SIZE];
        resizedBitmap.getPixels(pixels, 0, INPUT_SIZE, 0, 0, INPUT_SIZE, INPUT_SIZE);

        FloatBuffer buffer = ByteBuffer.allocateDirect(1 * 3 * INPUT_SIZE * INPUT_SIZE * 4)
                .order(ByteOrder.nativeOrder())
                .asFloatBuffer();

        // B. 手动 Normalize: (pixel/255 - mean) / std
        for (int i = 0; i < INPUT_SIZE * INPUT_SIZE; i++) {
            int pixel = pixels[i];
            
            // 提取 RGB (0-255)
            float r = ((pixel >> 16) & 0xFF) / 255.0f;
            float g = ((pixel >> 8) & 0xFF) / 255.0f;
            float b = (pixel & 0xFF) / 255.0f;

            // 归一化并填入 Buffer (NCHW 顺序)
            buffer.put(i, (r - MEAN[0]) / STD[0]); // R channel
            buffer.put(i + INPUT_SIZE * INPUT_SIZE, (g - MEAN[1]) / STD[1]); // G channel
            buffer.put(i + 2 * INPUT_SIZE * INPUT_SIZE, (b - MEAN[2]) / STD[2]); // B channel
        }
        return buffer;
    }

    private byte[] readAssetFile(Context context, String fileName) throws Exception {
        InputStream is = context.getAssets().open(fileName);
        ByteArrayOutputStream buffer = new ByteArrayOutputStream();
        int nRead;
        byte[] data = new byte[16384];
        while ((nRead = is.read(data, 0, data.length)) != -1) {
            buffer.write(data, 0, nRead);
        }
        return buffer.toByteArray();
    }
}
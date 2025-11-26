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
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

public class IrisDetector {
    private static final String TAG = "IrisDetector";
    private static final String MODEL_FILENAME = "detector_v2.onnx"; // 👈 确保文件名对
    private static final int INPUT_SIZE = 640;
    private static final float CONFIDENCE_THRESHOLD = 0.45f;
    private static final float IOU_THRESHOLD = 0.5f;

    private OrtEnvironment env;
    private OrtSession session;

    public IrisDetector(Context context) throws Exception {
        // 1. 初始化环境
        env = OrtEnvironment.getEnvironment();

        // 2. 读取模型文件到 byte[]
        // ONNX Runtime Android 有时直接读 assets 路径会有权限问题，读成流最稳
        byte[] modelArray = readAssetFile(context, MODEL_FILENAME);

        // 3. 创建会话
        session = env.createSession(modelArray, new OrtSession.SessionOptions());

        Log.d(TAG, "ONNX Model loaded successfully");
    }

    public List<Box> detect(Bitmap bitmap) {
        if (session == null) return new ArrayList<>();
        List<Box> results = new ArrayList<>();

        try {
            // 1. 预处理：Bitmap -> FloatBuffer (NCHW 格式, 1x3x640x640)
            // 这一步包含了 Resize (如果Bitmap不是640) 和 Normalize ( / 255.0)
            FloatBuffer inputBuffer = preprocess(bitmap);

            // 2. 创建 Tensor
            long[] shape = new long[]{1, 3, INPUT_SIZE, INPUT_SIZE};
            OnnxTensor inputTensor = OnnxTensor.createTensor(env, inputBuffer, shape);

            // 3. 运行推理
            // YOLOv8 只有一个输入，名字通常叫 "images"
            String inputName = session.getInputNames().iterator().next();
            Map<String, OnnxTensor> container = new HashMap<>();
            container.put(inputName, inputTensor);

            // 运行
            OrtSession.Result result = session.run(container);

            // 4. 解析输出
            // YOLOv8 输出通常是 [1, 5, 8400] (Float)
            // 或者 [1, 8400, 5] (取决于导出参数)
            // 我们先获取第一个输出
            float[][][] outputArray = (float[][][]) result.get(0).getValue();

            // 我们的 outputArray[0] 就是那个 [5, 8400] 或 [8400, 5] 的二维数组
            float[][] predictions = outputArray[0];

            // 自动判断维度方向
            // 如果 predictions.length == 5，说明是 [5, 8400] -> 需要按列读取
            // 如果 predictions.length == 8400，说明是 [8400, 5] -> 直接读取
            boolean isTransposed = predictions.length == 5;

            results = postProcess(predictions, isTransposed, bitmap.getWidth(), bitmap.getHeight());

            // 释放资源
            inputTensor.close();
            result.close();

        } catch (Exception e) {
            Log.e(TAG, "Inference failed", e);
        }
        return results;
    }

    /**
     * 将 Bitmap 转换为 NCHW 格式的 FloatBuffer
     * 并进行归一化 (pixel / 255.0)
     */
    private FloatBuffer preprocess(Bitmap bitmap) {
        Bitmap resizedBitmap = bitmap;
        if (bitmap.getWidth() != INPUT_SIZE || bitmap.getHeight() != INPUT_SIZE) {
            resizedBitmap = Bitmap.createScaledBitmap(bitmap, INPUT_SIZE, INPUT_SIZE, true);
        }

        int[] pixels = new int[INPUT_SIZE * INPUT_SIZE];
        resizedBitmap.getPixels(pixels, 0, INPUT_SIZE, 0, 0, INPUT_SIZE, INPUT_SIZE);

        // 分配 Buffer: 1 * 3 * 640 * 640 * 4 bytes
        FloatBuffer buffer = ByteBuffer.allocateDirect(1 * 3 * INPUT_SIZE * INPUT_SIZE * 4)
                .order(ByteOrder.nativeOrder())
                .asFloatBuffer();

        // 提取 RGB 分量并归一化，按 Planar (RRR...GGG...BBB) 顺序填入
        // 这是一个比较耗时的循环，生产环境可以用 C++ (JNI) 优化，但这里为了逻辑清晰先用 Java
        for (int i = 0; i < INPUT_SIZE * INPUT_SIZE; i++) {
            int pixel = pixels[i];
            // R
            buffer.put(i, ((pixel >> 16) & 0xFF) / 255.0f);
            // G (offset = area)
            buffer.put(i + INPUT_SIZE * INPUT_SIZE, ((pixel >> 8) & 0xFF) / 255.0f);
            // B (offset = 2 * area)
            buffer.put(i + 2 * INPUT_SIZE * INPUT_SIZE, (pixel & 0xFF) / 255.0f);
        }

        return buffer;
    }

    private List<Box> postProcess(float[][] output, boolean isTransposed, int imgWidth, int imgHeight) {
        List<Box> boxes = new ArrayList<>();
        int numAnchors = 8400;

        for (int i = 0; i < numAnchors; i++) {
            float cx_norm, cy_norm, w_norm, h_norm, score;

            if (isTransposed) {
                // 格式 [5, 8400] -> output[属性][索引]
                score = output[4][i];
                if (score > CONFIDENCE_THRESHOLD) {
                    cx_norm = output[0][i];
                    cy_norm = output[1][i];
                    w_norm  = output[2][i];
                    h_norm  = output[3][i];
                } else { continue; }
            } else {
                // 格式 [8400, 5] -> output[索引][属性]
                score = output[i][4];
                if (score > CONFIDENCE_THRESHOLD) {
                    cx_norm = output[i][0];
                    cy_norm = output[i][1];
                    w_norm  = output[i][2];
                    h_norm  = output[i][3];
                } else { continue; }
            }

            // 还原坐标
            float cx = cx_norm * imgWidth;
            float cy = cy_norm * imgHeight;
            float w  = w_norm  * imgWidth;
            float h  = h_norm  * imgHeight;

            float x1 = cx - (w / 2f);
            float y1 = cy - (h / 2f);
            float x2 = cx + (w / 2f);
            float y2 = cy + (h / 2f);

            // 边界保护
            x1 = Math.max(0, x1);
            y1 = Math.max(0, y1);
            x2 = Math.min(imgWidth, x2);
            y2 = Math.min(imgHeight, y2);

            boxes.add(new Box(x1, y1, x2, y2, score, 0));
        }

        return nms(boxes);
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

    // NMS 代码保持不变...
    private List<Box> nms(List<Box> boxes) {
        List<Box> selected = new ArrayList<>();
        Collections.sort(boxes, (b1, b2) -> Float.compare(b2.confidence, b1.confidence));
        while (!boxes.isEmpty()) {
            Box current = boxes.get(0);
            selected.add(current);
            boxes.remove(0);
            for (int i = 0; i < boxes.size(); i++) {
                if (calculateIoU(current.getRect(), boxes.get(i).getRect()) > IOU_THRESHOLD) {
                    boxes.remove(i);
                    i--;
                }
            }
        }
        return selected;
    }

    private float calculateIoU(android.graphics.RectF r1, android.graphics.RectF r2) {
        float intersectionLeft = Math.max(r1.left, r2.left);
        float intersectionTop = Math.max(r1.top, r2.top);
        float intersectionRight = Math.min(r1.right, r2.right);
        float intersectionBottom = Math.min(r1.bottom, r2.bottom);
        if (intersectionRight < intersectionLeft || intersectionBottom < intersectionTop) return 0f;
        float intersectionArea = (intersectionRight - intersectionLeft) * (intersectionBottom - intersectionTop);
        float r1Area = r1.width() * r1.height();
        float r2Area = r2.width() * r2.height();
        return intersectionArea / (r1Area + r2Area - intersectionArea);
    }
}
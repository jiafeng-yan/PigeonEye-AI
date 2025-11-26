package com.pigeon.iris.ml;

import android.content.Context;
import android.content.res.AssetFileDescriptor;
import android.graphics.Bitmap;
import android.graphics.RectF;
import org.tensorflow.lite.Interpreter;
import org.tensorflow.lite.support.common.ops.NormalizeOp;
import org.tensorflow.lite.support.image.ImageProcessor;
import org.tensorflow.lite.support.image.TensorImage;
import org.tensorflow.lite.support.image.ops.ResizeOp;
import org.tensorflow.lite.support.tensorbuffer.TensorBuffer;

import java.io.FileInputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.List;

public class IrisDetector_tflite {
    // 模型相关参数，必须与你 Python 训练时一致
    private static final String MODEL_FILENAME = "detector_v2_fp16.tflite"; // 确保文件名一致
    private static final int INPUT_SIZE = 640; 
    private static final float CONFIDENCE_THRESHOLD = 0.42f;
    private static final float IOU_THRESHOLD = 0.5f;

    private Interpreter interpreter;
    private ImageProcessor imageProcessor;

    public IrisDetector_tflite(Context context) throws IOException {
        // 初始化解释器
        Interpreter.Options options = new Interpreter.Options();
        // 如果需要 GPU 加速，可以在这里添加 Delegate
        interpreter = new Interpreter(loadModelFile(context), options);

        // 初始化图像预处理器 (Resize -> Normalize)
        // YOLOv8 默认输入是归一化到 [0, 1] 的 float32
        imageProcessor = new ImageProcessor.Builder()
                .add(new ResizeOp(INPUT_SIZE, INPUT_SIZE, ResizeOp.ResizeMethod.BILINEAR))
                .add(new NormalizeOp(0f, 255f)) // 像素值 / 255.0
                .build();
    }

    // 加载 Assets 中的模型文件
    private ByteBuffer loadModelFile(Context context) throws IOException {
        AssetFileDescriptor fileDescriptor = context.getAssets().openFd(MODEL_FILENAME);
        FileInputStream inputStream = new FileInputStream(fileDescriptor.getFileDescriptor());
        FileChannel fileChannel = inputStream.getChannel();
        long startOffset = fileDescriptor.getStartOffset();
        long declaredLength = fileDescriptor.getDeclaredLength();
        return fileChannel.map(FileChannel.MapMode.READ_ONLY, startOffset, declaredLength);
    }

    // 核心推理方法
    public List<Box> detect(Bitmap bitmap) {
        // 1. 预处理图片
        TensorImage tensorImage = new TensorImage(org.tensorflow.lite.DataType.FLOAT32);
        tensorImage.load(bitmap);
        tensorImage = imageProcessor.process(tensorImage);

        // 2. 准备输出 Buffer
        // YOLOv8n 输出形状: [1, 5, 8400] (1个batch, 4坐标+1置信度, 8400个锚框)
        // 注意：如果你有多个类别，形状是 [1, 4+class_num, 8400]
        TensorBuffer outputBuffer = TensorBuffer.createFixedSize(new int[]{1, 5, 8400}, org.tensorflow.lite.DataType.FLOAT32);

        // 3. 运行推理
        interpreter.run(tensorImage.getBuffer(), outputBuffer.getBuffer());

        // 4. 解析输出并进行 NMS
        float[] outputArray = outputBuffer.getFloatArray();
        return postProcess(outputArray, bitmap.getWidth(), bitmap.getHeight());
    }

    // 替换 com.pigeon.iris.ml.IrisDetector 中的 postProcess 方法

    private List<Box> postProcess(float[] output, int imgWidth, int imgHeight) {
        List<Box> boxes = new ArrayList<>();

        // 我们的模型输出形状是 [1, 5, 8400]
        // 5 代表: 0:cx, 1:cy, 2:w, 3:h, 4:score
        // 8400 代表: 8400 个锚框
        int numAnchors = 8400;

        // 在 [1, 5, 8400] 的平铺数组中，每个属性之间的偏移量是 8400
        // 内存结构: [cx0...cx8399] [cy0...cy8399] [w0...w8399] [h0...h8399] [s0...s8399]
        int offsetCX = 0;
        int offsetCY = 8400;
        int offsetW  = 8400 * 2;
        int offsetH  = 8400 * 3;
        int offsetScore = 8400 * 4;

        for (int i = 0; i < numAnchors; i++) {
            // 正确的读取方式：加上对应的 offset
            float score = output[i + offsetScore];

            // 只有分数达标才去计算坐标，节省 CPU
            if (score > CONFIDENCE_THRESHOLD) {
                float cx_norm = output[i + offsetCX];
                float cy_norm = output[i + offsetCY];
                float w_norm  = output[i + offsetW];
                float h_norm  = output[i + offsetH];

                // 还原坐标 (归一化 -> 绝对像素)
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
        }

        return nms(boxes);
    }

    private List<Box> nms(List<Box> boxes) {
        List<Box> selected = new ArrayList<>();
        // 按置信度从高到低排序
        Collections.sort(boxes, new Comparator<Box>() {
            @Override
            public int compare(Box b1, Box b2) {
                return Float.compare(b2.confidence, b1.confidence);
            }
        });

        while (!boxes.isEmpty()) {
            Box current = boxes.get(0);
            selected.add(current);
            boxes.remove(0);

            // 移除与当前框重叠度高的框
            for (int i = 0; i < boxes.size(); i++) {
                if (calculateIoU(current.getRect(), boxes.get(i).getRect()) > IOU_THRESHOLD) {
                    boxes.remove(i);
                    i--;
                }
            }
        }
        return selected;
    }

    private float calculateIoU(RectF r1, RectF r2) {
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
package com.pigeon.iris.utils;

import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.ImageFormat;
import android.graphics.Matrix;
import android.graphics.Rect;
import android.graphics.YuvImage;
import androidx.camera.core.ImageProxy;
import java.io.ByteArrayOutputStream;
import java.nio.ByteBuffer;

public class ImageUtils {

    /**
     * 将 RGBA_8888 格式的 ImageProxy 转换为 Bitmap
     */
    public static Bitmap imageProxyToBitmap(ImageProxy image) {
        // 1. 直接获取像素数据
        ByteBuffer buffer = image.getPlanes()[0].getBuffer();

        // 2. 创建对应的 Bitmap 容器
        Bitmap bitmap = Bitmap.createBitmap(image.getWidth(), image.getHeight(), Bitmap.Config.ARGB_8888);

        // 3. 极速填充
        buffer.rewind();
        bitmap.copyPixelsFromBuffer(buffer);

        // 4. 处理旋转
        return rotateBitmap(bitmap, image.getImageInfo().getRotationDegrees());
    }

    /**
     * 从原图中裁剪出中心正方形区域
     */
    public static Bitmap cropCenterSquare(Bitmap source) {
        int width = source.getWidth();
        int height = source.getHeight();
        int newSize = Math.min(width, height);

        // 计算裁剪起始点 (居中)
        int cropX = (width - newSize) / 2;
        int cropY = (height - newSize) / 2;

        return Bitmap.createBitmap(source, cropX, cropY, newSize, newSize);
    }


    private static Bitmap rotateBitmap(Bitmap bitmap, int rotationDegrees) {
        if (rotationDegrees == 0) return bitmap;
        Matrix matrix = new Matrix();
        matrix.postRotate(rotationDegrees);
        return Bitmap.createBitmap(bitmap, 0, 0, bitmap.getWidth(), bitmap.getHeight(), matrix, true);
    }
}
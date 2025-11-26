package com.pigeon.iris.views;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.RectF;
import android.util.AttributeSet;
import android.view.View;
import com.pigeon.iris.ml.Box;
import java.util.ArrayList;
import java.util.List;

public class OverlayView extends View {
    private List<Box> results = new ArrayList<>();
    private Paint boxPaint;
    private Paint textPaint;
    private Paint textBgPaint;
    private Paint guidePaint;
    private Paint maskPaint;
    private RectF scanRect = new RectF();

    // 坐标映射参数
    private float scaleFactor = 1.0f;
    private float postOffsetX = 0f;
    private float postOffsetY = 0f;

    // 输入图片的原始尺寸 (Full Bitmap)
    private int imgWidth = 1;
    private int imgHeight = 1;
    // Crop 在原图中的偏移量
    private float cropOffsetX = 0f;
    private float cropOffsetY = 0f;

    public OverlayView(Context context, AttributeSet attrs) {
        super(context, attrs);
        initPaints();
    }

    private void initPaints() {
        // 红色检测框
        boxPaint = new Paint();
        boxPaint.setColor(Color.RED);
        boxPaint.setStyle(Paint.Style.STROKE);
        boxPaint.setStrokeWidth(5f);

        // 2. 文字 (保持白色，稍微加粗一点更清晰)
        textPaint = new Paint();
        textPaint.setColor(Color.WHITE);
        textPaint.setTextSize(40f);
        textPaint.setStyle(Paint.Style.FILL);
        textPaint.setFakeBoldText(true); // 👈 加粗

        // 3. 【新增】文字背景 (半透明黑色)
        textBgPaint = new Paint();
        textBgPaint.setColor(Color.BLACK);
        textBgPaint.setStyle(Paint.Style.FILL);
        textBgPaint.setAlpha(160); // 0-255，160大约是60%不透明度

        // 扫描框 (白色)
        guidePaint = new Paint();
        guidePaint.setColor(Color.WHITE);
        guidePaint.setStyle(Paint.Style.STROKE);
        guidePaint.setStrokeWidth(5f);

        // 遮罩
        maskPaint = new Paint();
        maskPaint.setColor(Color.parseColor("#80000000"));
        maskPaint.setStyle(Paint.Style.FILL);
    }

    /**
     * 设置检测结果 (核心入口)
     * @param results 检测结果 (相对于 Crop 后的正方形小图)
     * @param fullImgWidth 原图宽度 (Camera Bitmap)
     * @param fullImgHeight 原图高度 (Camera Bitmap)
     * @param cropOffsetX Crop 区域在原图的 X 偏移
     * @param cropOffsetY Crop 区域在原图的 Y 偏移
     */
    public void setResults(List<Box> results, int fullImgWidth, int fullImgHeight, float cropOffsetX, float cropOffsetY) {
        this.results = results;
        this.imgWidth = fullImgWidth;
        this.imgHeight = fullImgHeight;
        this.cropOffsetX = cropOffsetX;
        this.cropOffsetY = cropOffsetY;

        // 每次设置数据时，重新计算屏幕映射关系
        updateTransformation();
        postInvalidate();
    }

    private void updateTransformation() {
        float viewWidth = getWidth();
        float viewHeight = getHeight();

        // 防止除以0
        if (imgWidth == 0 || imgHeight == 0 || viewWidth == 0 || viewHeight == 0) return;

        // 计算 PreviewView 的缩放逻辑 (Fill Center)
        // 它是取宽缩放比和高缩放比中 较大的 那个，确保铺满屏幕
        float scaleX = viewWidth / imgWidth;
        float scaleY = viewHeight / imgHeight;

        this.scaleFactor = Math.max(scaleX, scaleY);

        // 计算铺满后，图片在屏幕上的偏移量 (居中)
        // 如果是竖屏，图片通常会被放大并切掉左右两边(或上下)
        float scaledWidth = imgWidth * scaleFactor;
        float scaledHeight = imgHeight * scaleFactor;

        this.postOffsetX = (viewWidth - scaledWidth) / 2f;
        this.postOffsetY = (viewHeight - scaledHeight) / 2f;
    }

    @Override
    protected void onLayout(boolean changed, int left, int top, int right, int bottom) {
        super.onLayout(changed, left, top, right, bottom);
        // 更新扫描框 (屏幕中心正方形 75%)
        int size = Math.min(getWidth(), getHeight()) * 3 / 4;
        float cx = getWidth() / 2f;
        float cy = getHeight() / 2f;
        scanRect.set(cx - size / 2f, cy - size / 2f, cx + size / 2f, cy + size / 2f);
    }

    @Override
    public void draw(Canvas canvas) {
        super.draw(canvas);

        // 1. 绘制遮罩
        canvas.drawRect(0, 0, getWidth(), scanRect.top, maskPaint);
        canvas.drawRect(0, scanRect.bottom, getWidth(), getHeight(), maskPaint);
        canvas.drawRect(0, scanRect.top, scanRect.left, scanRect.bottom, maskPaint);
        canvas.drawRect(scanRect.right, scanRect.top, getWidth(), scanRect.bottom, maskPaint);

        // 2. 绘制扫描框
        canvas.drawRect(scanRect, guidePaint);

        // 3. 绘制检测框
        for (Box box : results) {
            RectF rect = box.getRect();

            // === 坐标三级跳 ===

            // Step 1: 还原到 全尺寸 Bitmap 坐标系
            // (模型输出是相对于 Crop 小图的，加上 offset 变回原图坐标)
            float left_bmp = rect.left + cropOffsetX;
            float top_bmp = rect.top + cropOffsetY;
            float right_bmp = rect.right + cropOffsetX;
            float bottom_bmp = rect.bottom + cropOffsetY;

            // Step 2: 映射到 屏幕 View 坐标系
            // (乘以缩放比例，加上屏幕居中偏移)
            float left_screen = left_bmp * scaleFactor + postOffsetX;
            float top_screen = top_bmp * scaleFactor + postOffsetY;
            float right_screen = right_bmp * scaleFactor + postOffsetX;
            float bottom_screen = bottom_bmp * scaleFactor + postOffsetY;

            // 1. 画检测框
            canvas.drawRect(left_screen, top_screen, right_screen, bottom_screen, boxPaint);

            // 2. 准备文字内容
            String text = String.format("%.0f%%", box.confidence * 100); // 改成百分比显示 (e.g., "85%")

            // 3. 【新增】绘制文字背景标签
            // 计算文字占用的宽高
            float textWidth = textPaint.measureText(text);
            float textSize = textPaint.getTextSize();
            float padding = 10f; // 文字四周留点空隙

            // 背景矩形的位置：画在检测框的左上角上方
            // (left, top - 文字高度 - padding, left + 文字宽度 + padding, top)
            RectF textBgRect = new RectF(
                    left_screen,
                    top_screen - textSize - padding,
                    left_screen + textWidth + padding * 2,
                    top_screen
            );

            // 如果框太靠上，把文字画在框里面，防止画出屏幕外
            if (textBgRect.top < 0) {
                textBgRect.offset(0, textSize + padding + 10);
            }

            // 画背景
            canvas.drawRect(textBgRect, textBgPaint);

            // 4. 画文字 (画在背景矩形之上)
            // 文字的 x,y 是基线坐标，所以要微调一下
            canvas.drawText(text, textBgRect.left + padding, textBgRect.bottom - padding/2, textPaint);
        }
    }

    // 在 OverlayView 类中添加 回调接口

    // 1. 定义点击回调接口
    public interface OnBoxClickListener {
        void onBoxClick(Box box);
    }

    private OnBoxClickListener listener;

    public void setOnBoxClickListener(OnBoxClickListener listener) {
        this.listener = listener;
    }

    // 2. 处理触摸事件
    @Override
    public boolean onTouchEvent(android.view.MotionEvent event) {
        if (event.getAction() == android.view.MotionEvent.ACTION_DOWN) {
            float x = event.getX();
            float y = event.getY();

            // 倒序遍历（如果有重叠，优先响应最上面的框）
            for (int i = results.size() - 1; i >= 0; i--) {
                Box box = results.get(i);

                // 重新计算屏幕上的坐标 (逻辑与 draw 方法一致)
                // 这里我们为了简单，可以在 draw 的时候把屏幕坐标存进 Box 或者一个临时列表
                // 但为了代码解耦，我们这里重新算一遍映射
                float left_bmp = box.x1 + cropOffsetX;
                float top_bmp = box.y1 + cropOffsetY;
                float right_bmp = box.x2 + cropOffsetX;
                float bottom_bmp = box.y2 + cropOffsetY;

                float left_screen = left_bmp * scaleFactor + postOffsetX;
                float top_screen = top_bmp * scaleFactor + postOffsetY;
                float right_screen = right_bmp * scaleFactor + postOffsetX;
                float bottom_screen = bottom_bmp * scaleFactor + postOffsetY;

                RectF screenRect = new RectF(left_screen, top_screen, right_screen, bottom_screen);

                // 增加一点点击容错范围 (比如扩大 20px)
                screenRect.inset(-20, -20);

                if (screenRect.contains(x, y)) {
                    if (listener != null) {
                        listener.onBoxClick(box);
                        return true; // 消费事件
                    }
                }
            }
        }
        return super.onTouchEvent(event);
    }
}
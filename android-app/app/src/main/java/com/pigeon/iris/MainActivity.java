package com.pigeon.iris;

import android.Manifest;
import android.content.Context;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.graphics.Bitmap;
import android.graphics.RectF;
import android.os.Bundle;
import android.util.Log;
import android.widget.TextView;
import android.widget.Toast;

import androidx.annotation.NonNull;
import androidx.appcompat.app.AppCompatActivity;
import androidx.camera.core.CameraSelector;
import androidx.camera.core.ImageAnalysis;
import androidx.camera.core.Preview;
import androidx.camera.lifecycle.ProcessCameraProvider;
import androidx.camera.view.PreviewView;
import androidx.core.app.ActivityCompat;
import androidx.core.content.ContextCompat;

import com.pigeon.iris.ml.Box;
import com.pigeon.iris.ml.IrisDetector;
import com.pigeon.iris.ml.FeatureExtractor;
import com.pigeon.iris.utils.ImageUtils;
import com.pigeon.iris.views.OverlayView;
import com.google.common.util.concurrent.ListenableFuture;

import java.io.FileOutputStream;
import java.io.IOException;
import java.util.List;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public class MainActivity extends AppCompatActivity {
    private static final String TAG = "IrisApp";
    private static final int PERMISSION_REQUEST_CODE = 10;

    private PreviewView viewFinder;
    private OverlayView overlayView;
    private TextView tvInferenceTime;

    private ExecutorService cameraExecutor;
    private IrisDetector irisDetector;

    private FeatureExtractor featureExtractor;
    // 用于暂存上一次提取的特征，做测试用
//    private float[] lastVector = null;
    private android.view.View loadingLayout;

    // 1. 添加成员变量
    private Bitmap currentFullBitmap; // 暂存当前帧，用于点击时的裁剪
    private boolean isPaused = false; // 防止重复点击

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        // 1. 初始化视图
        viewFinder = findViewById(R.id.viewFinder);
        overlayView = findViewById(R.id.overlayView);
        tvInferenceTime = findViewById(R.id.tvInferenceTime);
        loadingLayout = findViewById(R.id.loadingLayout);

        // 2. 在 onCreate 中设置监听器
        overlayView.setOnBoxClickListener(clickedBox -> {
            if (isPaused || currentFullBitmap == null) return;
            isPaused = true;

            // ➤➤➤ 显示 Loading 动画
            runOnUiThread(() -> loadingLayout.setVisibility(android.view.View.VISIBLE));

            // 后台处理
            cameraExecutor.execute(() -> {
                try {
                    handleIrisSelection(clickedBox);
                } catch (Exception e) {
                    isPaused = false;
                    // 出错也要隐藏 Loading
                    runOnUiThread(() -> {
                        loadingLayout.setVisibility(android.view.View.GONE);
                        Toast.makeText(this, "处理失败: " + e.getMessage(), Toast.LENGTH_SHORT).show();
                    });
                }
            });
        });

        // 2. 初始化模型
        try {
            irisDetector = new IrisDetector(this);
            featureExtractor = new FeatureExtractor(this); // 👈 新增
            Log.d(TAG, "Model loaded successfully");
        } catch (Exception e) {
            Log.e(TAG, "Error loading model", e);
            Toast.makeText(this, "模型加载失败!", Toast.LENGTH_LONG).show();
            finish();
        }

        // 3. 检查权限并启动相机
        if (allPermissionsGranted()) {
            startCamera();
        } else {
            ActivityCompat.requestPermissions(this, new String[]{Manifest.permission.CAMERA}, PERMISSION_REQUEST_CODE);
        }

        cameraExecutor = Executors.newSingleThreadExecutor();
    }

    private void startCamera() {
        ListenableFuture<ProcessCameraProvider> cameraProviderFuture = ProcessCameraProvider.getInstance(this);

        cameraProviderFuture.addListener(() -> {
            try {
                ProcessCameraProvider cameraProvider = cameraProviderFuture.get();

                // 预览用例
                Preview preview = new Preview.Builder().build();
                preview.setSurfaceProvider(viewFinder.getSurfaceProvider());

                // 分析用例 (核心逻辑)
                ImageAnalysis imageAnalysis = new ImageAnalysis.Builder()
                        // 👇 【核心修改】强制让相机输出彩色 RGBA 格式，不要 YUV
                        .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                        // 策略：非阻塞，如果处理不过来就丢帧 (保持实时性)
                        .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                        .build();

                imageAnalysis.setAnalyzer(cameraExecutor, image -> {
                            // 1. 暂停检测逻辑：如果正在跳转或分析中，直接关闭流并返回
                            if (isPaused) {
                                image.close();
                                return;
                            }
                            try {
                                long startTime = System.currentTimeMillis();

                                // A. 转换图片 (这是全图，可能是 1080x1920)
                                Bitmap fullBitmap = ImageUtils.imageProxyToBitmap(image);

                                // B. 【关键步骤】裁剪中心正方形
                                // 我们只把这个正方形喂给模型，彻底消除拉伸形变
                                Bitmap croppedBitmap = ImageUtils.cropCenterSquare(fullBitmap);
                                currentFullBitmap = croppedBitmap;

                                // C. 运行推理 (输入是正方形，模型也是正方形，完美匹配！)
                                // ... (Stage 1 代码不变: 裁剪中心正方形 -> Detect) ...
                                List<Box> results = irisDetector.detect(croppedBitmap);

                                long inferenceTime = System.currentTimeMillis() - startTime;

                                // D. 计算偏移量 (用于 UI 还原坐标)
                                // Crop 区域左上角在原图中的坐标
                                float offsetX = (fullBitmap.getWidth() - croppedBitmap.getWidth()) / 2f;
                                float offsetY = (fullBitmap.getHeight() - croppedBitmap.getHeight()) / 2f;

                                // E. 更新 UI
                                runOnUiThread(() -> {
                                    // 将结果传给 OverlayView，它会自动处理点击事件
                                    overlayView.setResults(
                                            results,
                                            fullBitmap.getWidth(),
                                            fullBitmap.getHeight(),
                                            offsetX,
                                            offsetY
                                    );

                                    tvInferenceTime.setText("Inference: " + inferenceTime + "ms");
                                });

                            } catch (Exception e) {
                                Log.e(TAG, "Analysis error", e);
                            } finally {
                                // 无论如何，必须关闭 image，否则相机流会卡死
                                image.close();
                            }
                        });

                // 绑定生命周期
                CameraSelector cameraSelector = CameraSelector.DEFAULT_BACK_CAMERA;
                cameraProvider.unbindAll();
                cameraProvider.bindToLifecycle(this, cameraSelector, preview, imageAnalysis);

            } catch (ExecutionException | InterruptedException e) {
                Log.e(TAG, "Use case binding failed", e);
            }
        }, ContextCompat.getMainExecutor(this));
    }

    private boolean allPermissionsGranted() {
        return ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED;
    }

    @Override
    public void onRequestPermissionsResult(int requestCode, @NonNull String[] permissions, @NonNull int[] grantResults) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);
        if (requestCode == PERMISSION_REQUEST_CODE) {
            if (allPermissionsGranted()) {
                startCamera();
            } else {
                Toast.makeText(this, "请开启相机权限", Toast.LENGTH_SHORT).show();
                finish();
            }
        }
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        cameraExecutor.shutdown();
    }

    /**
     * 从检测结果中找到距离屏幕中心最近的那个框 (C位优先)
     */
    private Box findCenterBox(List<Box> boxes, int imgWidth, int imgHeight) {
        if (boxes == null || boxes.isEmpty()) return null;

        float centerX = imgWidth / 2f;
        float centerY = imgHeight / 2f;

        Box bestBox = null;
        float minDistance = Float.MAX_VALUE;

        for (Box box : boxes) {
            // 计算框的中心点
            float boxCX = (box.x1 + box.x2) / 2f;
            float boxCY = (box.y1 + box.y2) / 2f;

            // 计算到图片中心的欧氏距离
            float distance = (float) Math.sqrt(Math.pow(boxCX - centerX, 2) + Math.pow(boxCY - centerY, 2));

            if (distance < minDistance) {
                minDistance = distance;
                bestBox = box;
            }
        }
        return bestBox;
    }

    // 4. 实现点击处理逻辑
    private void handleIrisSelection(Box box) {
        // A. 再次裁剪：从正方形图中扣出虹膜
        RectF rect = box.getRect();
        // 边界检查...
        int x = Math.max(0, (int) rect.left);
        int y = Math.max(0, (int) rect.top);
        int w = (int) rect.width();
        int h = (int) rect.height();

        if (x + w > currentFullBitmap.getWidth()) w = currentFullBitmap.getWidth() - x;
        if (y + h > currentFullBitmap.getHeight()) h = currentFullBitmap.getHeight() - y;

        Bitmap irisCrop = Bitmap.createBitmap(currentFullBitmap, x, y, w, h);

        // B. 特征提取 (只对用户选中的这一个做提取，省电！)
        float[] vector = featureExtractor.extract(irisCrop);

        // C. 保存图片到本地 (为了传给下一个页面)
        try {
            FileOutputStream fos = openFileOutput("temp_iris.png", Context.MODE_PRIVATE);
            irisCrop.compress(Bitmap.CompressFormat.PNG, 100, fos);
            fos.close();
        } catch (Exception e) { e.printStackTrace(); }

        // D. 跳转页面
        Intent intent = new Intent(MainActivity.this, AnalysisActivity.class);
        intent.putExtra("feature_vector", vector);
        startActivity(intent);
    }

    // 5. 在 onResume 中恢复状态
    @Override
    protected void onResume() {
        super.onResume();
        isPaused = false;
        // ➤➤➤ 隐藏 Loading (当用户按返回键回来时)
        if (loadingLayout != null) {
            loadingLayout.setVisibility(android.view.View.GONE);
        }
    }
}
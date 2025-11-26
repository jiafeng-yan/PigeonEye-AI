package com.pigeon.iris;

import android.content.Intent;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.net.Uri;
import android.os.Bundle;
import android.provider.MediaStore;
import android.widget.Button;
import android.widget.ImageView;
import android.widget.TextView;
import android.widget.Toast;

import androidx.annotation.Nullable;
import androidx.appcompat.app.AppCompatActivity;

import com.pigeon.iris.ml.FeatureExtractor;
import com.pigeon.iris.utils.BloodlineManager;
import com.pigeon.iris.utils.MathUtils;

import java.io.FileInputStream;
import java.util.List;

public class AnalysisActivity extends AppCompatActivity {
    private static final int REQUEST_PICK_IMAGE = 101;

    private ImageView ivIris;
    private TextView tvResult;

    private FeatureExtractor featureExtractor;
    private BloodlineManager bloodlineManager;

    // 当前页面的主向量 (刚才扫描的那只)
    private float[] currentVector;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_analysis);

        ivIris = findViewById(R.id.ivIris);
        tvResult = findViewById(R.id.tvResult);
        Button btnCompare = findViewById(R.id.btnCompare);
        Button btnSearch = findViewById(R.id.btnSearch);

        // 1. 初始化模型和数据库
        try {
            featureExtractor = new FeatureExtractor(this);
            bloodlineManager = new BloodlineManager(this);
        } catch (Exception e) {
            tvResult.setText("模型加载失败: " + e.getMessage());
        }

        // 2. 接收 Intent 数据
        currentVector = getIntent().getFloatArrayExtra("feature_vector");

        // 读取缓存的图片
        try {
            FileInputStream fis = openFileInput("temp_iris.png");
            Bitmap bmp = BitmapFactory.decodeStream(fis);
            ivIris.setImageBitmap(bmp);
            fis.close();
        } catch (Exception e) { e.printStackTrace(); }

        // 3. 功能一：1:1 比对
        btnCompare.setOnClickListener(v -> {
            // 打开系统相册选择另一张图片
            Intent intent = new Intent(Intent.ACTION_PICK, MediaStore.Images.Media.EXTERNAL_CONTENT_URI);
            startActivityForResult(intent, REQUEST_PICK_IMAGE);
        });

        // 4. 功能二：血统库搜索
        btnSearch.setOnClickListener(v -> {
            if (currentVector == null) return;

            // 搜索 Top N
            List<BloodlineManager.PigeonProfile> results = bloodlineManager.search(currentVector);

            // 显示前 3 名
            StringBuilder sb = new StringBuilder("🔍 搜索结果 (Top 3):\n\n");
            for (int i = 0; i < Math.min(3, results.size()); i++) {
                BloodlineManager.PigeonProfile p = results.get(i);
                sb.append(String.format("%d. %s\n   相似度: %.2f%%\n", i+1, p.name, p.similarityScore * 100));
            }
            tvResult.setText(sb.toString());
        });
    }

    // 处理相册选图结果
    @Override
    protected void onActivityResult(int requestCode, int resultCode, @Nullable Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode == REQUEST_PICK_IMAGE && resultCode == RESULT_OK && data != null) {
            Uri imageUri = data.getData();
            try {
                // 读取选中的图片
                Bitmap otherBitmap = MediaStore.Images.Media.getBitmap(this.getContentResolver(), imageUri);

                // 提取特征 (这里其实应该先跑一遍 Detector 裁剪眼睛，为了演示我们直接喂全图)
                // 在真实场景中，建议在这里也调用 IrisDetector 做一下裁剪
                float[] otherVector = featureExtractor.extract(otherBitmap);

                // 计算相似度
                float similarity = MathUtils.cosineSimilarity(currentVector, otherVector);

                // 显示结果
                String res = String.format("⚖️ 1:1 比对结果:\n\n相似度: %.2f%%\n\n判定: %s",
                        similarity * 100,
                        similarity > 0.8 ? "同一血统 (高度相似)" : "非同一血统");

                tvResult.setText(res);

            } catch (Exception e) {
                Toast.makeText(this, "图片处理失败", Toast.LENGTH_SHORT).show();
            }
        }
    }
}
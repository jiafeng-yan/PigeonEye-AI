package com.pigeon.iris.utils;

public class MathUtils {

    /**
     * 计算两个向量的余弦相似度
     * 公式: (A . B) / (||A|| * ||B||)
     * 由于我们在 Python 导出模型前做了 L2 Normalize，向量长度已经为 1，
     * 所以这里直接计算点积 (Dot Product) 即可。
     */
    public static float cosineSimilarity(float[] v1, float[] v2) {
        if (v1 == null || v2 == null || v1.length != v2.length) {
            return 0f;
        }

        float dotProduct = 0f;
        float normA = 0f;
        float normB = 0f;

        for (int i = 0; i < v1.length; i++) {
            dotProduct += v1[i] * v2[i];
            normA += Math.pow(v1[i], 2);
            normB += Math.pow(v2[i], 2);
        }

        // 防止除以 0
        if (normA == 0 || normB == 0) return 0f;

        return (float) (dotProduct / (Math.sqrt(normA) * Math.sqrt(normB)));
    }
}
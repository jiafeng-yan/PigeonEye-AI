package com.pigeon.iris.utils;

import android.content.Context;
import org.json.JSONArray;
import org.json.JSONObject;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import android.util.JsonReader;
import java.io.InputStreamReader;

public class BloodlineManager {

    public static class PigeonProfile implements Comparable<PigeonProfile> {
        public String id;
        public String name;
        public float[] vector;
        public float similarityScore;

        public PigeonProfile(String id, String name, float[] vector) {
            this.id = id;
            this.name = name;
            this.vector = vector;
        }

        @Override
        public int compareTo(PigeonProfile other) {
            return Float.compare(other.similarityScore, this.similarityScore);
        }
    }

    private List<PigeonProfile> database = new ArrayList<>();

    // 修改构造函数，传入 Context 以便读取 assets
    public BloodlineManager(Context context) {
        loadDatabase(context);
    }

    private void loadDatabase(Context context) {
        try {
            InputStream is = context.getAssets().open("bloodline_db.json");
            // 使用 JsonReader 进行流式读取，不占用大量内存
            JsonReader reader = new JsonReader(new InputStreamReader(is, StandardCharsets.UTF_8));

            reader.beginArray(); // 开始读取数组 [
            while (reader.hasNext()) {
                readPigeonProfile(reader);
            }
            reader.endArray(); // 结束读取数组 ]
            reader.close();

        } catch (Exception e) {
            e.printStackTrace();
        }
    }

    private void readPigeonProfile(JsonReader reader) throws Exception {
        String id = "";
        String name = "未知血统";
        float[] vector = null;

        reader.beginObject(); // 开始读取对象 {
        while (reader.hasNext()) {
            String key = reader.nextName();
            if (key.equals("id")) {
                id = reader.nextString();
            } else if (key.equals("name")) {
                name = reader.nextString();
            } else if (key.equals("vector")) {
                vector = readVector(reader);
            } else {
                reader.skipValue(); // 跳过不认识的字段
            }
        }
        reader.endObject(); // 结束读取对象 }

        if (vector != null) {
            database.add(new PigeonProfile(id, name, vector));
        }
    }

    private float[] readVector(JsonReader reader) throws Exception {
        List<Float> tempVec = new ArrayList<>();

        reader.beginArray(); // 开始读取向量数组 [
        while (reader.hasNext()) {
            tempVec.add((float) reader.nextDouble());
        }
        reader.endArray(); // 结束读取向量数组 ]

        // 转为 float[]
        float[] result = new float[tempVec.size()];
        for (int i = 0; i < tempVec.size(); i++) {
            result[i] = tempVec.get(i);
        }
        return result;
    }

    public List<PigeonProfile> search(float[] queryVector) {
        if (database.isEmpty()) return new ArrayList<>();

        for (PigeonProfile profile : database) {
            profile.similarityScore = MathUtils.cosineSimilarity(queryVector, profile.vector);
        }
        Collections.sort(database);
        return database;
    }
}
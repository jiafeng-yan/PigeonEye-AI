package com.pigeon.iris.ml;

import android.graphics.RectF;

public class Box {
    public float x1, y1, x2, y2;
    public float confidence;
    public int labelId;

    public Box(float x1, float y1, float x2, float y2, float confidence, int labelId) {
        this.x1 = x1;
        this.y1 = y1;
        this.x2 = x2;
        this.y2 = y2;
        this.confidence = confidence;
        this.labelId = labelId;
    }

    public RectF getRect() {
        return new RectF(x1, y1, x2, y2);
    }
}
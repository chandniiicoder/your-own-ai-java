package com.yourownai;

import java.util.List;

public final class DistanceMetrics {

    private DistanceMetrics() {
    }

    public static float euclidean(List<Float> a, List<Float> b) {
        float sum = 0.0f;

        for (int i = 0; i < a.size(); i++) {
            float difference = a.get(i) - b.get(i);
            sum += difference * difference;
        }

        return (float) Math.sqrt(sum);
    }

    public static float cosine(List<Float> a, List<Float> b) {
        float dot = 0.0f;
        float normA = 0.0f;
        float normB = 0.0f;

        for (int i = 0; i < a.size(); i++) {
            dot += a.get(i) * b.get(i);
            normA += a.get(i) * a.get(i);
            normB += b.get(i) * b.get(i);
        }

        if (normA < 1e-9f || normB < 1e-9f) {
            return 1.0f;
        }

        return 1.0f
                - dot / ((float) Math.sqrt(normA) * (float) Math.sqrt(normB));
    }

    public static float manhattan(List<Float> a, List<Float> b) {
        float sum = 0.0f;

        for (int i = 0; i < a.size(); i++) {
            sum += Math.abs(a.get(i) - b.get(i));
        }

        return sum;
    }

    public static DistanceFunction getDistanceFunction(String metric) {
        if ("cosine".equals(metric)) {
            return DistanceMetrics::cosine;
        }

        if ("manhattan".equals(metric)) {
            return DistanceMetrics::manhattan;
        }

        return DistanceMetrics::euclidean;
    }

    @FunctionalInterface
    public interface DistanceFunction {
        float calculate(List<Float> a, List<Float> b);
    }
}
package com.yourownai;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;

public class BruteForce {

    public List<VectorItem> items = new ArrayList<>();

    public void insert(VectorItem item) {
        items.add(item);
    }

    public List<Result> knn(
            List<Float> query,
            int k,
            DistanceMetrics.DistanceFunction distanceFunction) {

        List<Result> results = new ArrayList<>();

        for (VectorItem item : items) {
            float distance = distanceFunction.calculate(query, item.emb);
            results.add(new Result(item, distance));
        }

        results.sort(Comparator.comparingDouble(r -> r.distance));

        if (results.size() > k) {
            return new ArrayList<>(results.subList(0, k));
        }

        return results;
    }

    public void remove(int id) {
        items.removeIf(item -> item.id == id);
    }

    public static class Result {
        public VectorItem item;
        public float distance;

        public Result(VectorItem item, float distance) {
            this.item = item;
            this.distance = distance;
        }
    }
}
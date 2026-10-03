package com.yourownai;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.PriorityQueue;

public class KDTree {

    private static class KDNode {
        VectorItem item;
        KDNode left;
        KDNode right;
        int axis;

        KDNode(VectorItem item, int axis) {
            this.item = item;
            this.axis = axis;
        }
    }

    private KDNode root;
    private final int dims;

    public KDTree(int dims) {
        this.dims = dims;
    }

    public void insert(VectorItem item) {
        root = insertRecursive(root, item, 0);
    }

    private KDNode insertRecursive(KDNode node, VectorItem item, int depth) {
        if (node == null) {
            return new KDNode(item, depth % dims);
        }

        int axis = node.axis;

        if (item.emb.get(axis) < node.item.emb.get(axis)) {
            node.left = insertRecursive(node.left, item, depth + 1);
        } else {
            node.right = insertRecursive(node.right, item, depth + 1);
        }

        return node;
    }

    public List<Result> knn(
            List<Float> query,
            int k,
            DistanceMetrics.DistanceFunction distanceFunction) {

        PriorityQueue<Result> best = new PriorityQueue<>(
                Comparator.comparingDouble((Result r) -> r.distance).reversed()
        );

        search(root, query, k, distanceFunction, best);

        List<Result> results = new ArrayList<>(best);
        results.sort(Comparator.comparingDouble(r -> r.distance));

        return results;
    }

    private void search(
            KDNode node,
            List<Float> query,
            int k,
            DistanceMetrics.DistanceFunction distanceFunction,
            PriorityQueue<Result> best) {

        if (node == null) {
            return;
        }

        float distance = distanceFunction.calculate(query, node.item.emb);

        if (best.size() < k) {
            best.offer(new Result(node.item, distance));
        } else if (distance < best.peek().distance) {
            best.poll();
            best.offer(new Result(node.item, distance));
        }

        int axis = node.axis;

        float difference =
                query.get(axis) - node.item.emb.get(axis);

        KDNode near;
        KDNode far;

        if (difference < 0) {
            near = node.left;
            far = node.right;
        } else {
            near = node.right;
            far = node.left;
        }

        search(near, query, k, distanceFunction, best);

        float axisDistance = Math.abs(difference);

        if (best.size() < k || axisDistance < best.peek().distance) {
            search(far, query, k, distanceFunction, best);
        }
    }

    public void rebuild(List<VectorItem> items) {
        root = null;

        for (VectorItem item : items) {
            insert(item);
        }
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
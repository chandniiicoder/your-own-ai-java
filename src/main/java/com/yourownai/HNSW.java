package com.yourownai;

import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.PriorityQueue;
import java.util.Random;
import java.util.Set;

public class HNSW {

    private static class Node {
        VectorItem item;
        int maxLyr;
        List<List<Integer>> nbrs;

        Node(VectorItem item, int maxLyr) {
            this.item = item;
            this.maxLyr = maxLyr;
            this.nbrs = new ArrayList<>();

            for (int i = 0; i <= maxLyr; i++) {
                this.nbrs.add(new ArrayList<>());
            }
        }
    }

    private final Map<Integer, Node> graph = new HashMap<>();

    private final int M;
    private final int M0;
    private final int efBuild;
    private final float mL;

    private int topLayer = -1;
    private int entryPoint = -1;

    private final Random rng;

    private int randLevel() {
        float u = rng.nextFloat();

        // Java Random.nextFloat() can theoretically return 0,
        // so protect the logarithm exactly where needed.
        if (u <= 0.0f) {
            u = Float.MIN_VALUE;
        }

        return (int) Math.floor(-Math.log(u) * mL);
    }

    private List<Result> searchLayer(
            List<Float> query,
            int entryPoint,
            int ef,
            int layer,
            DistanceMetrics.DistanceFunction distance) {

        Set<Integer> visited = new HashSet<>();

        PriorityQueue<Result> candidates =
                new PriorityQueue<>(Comparator.comparingDouble(r -> r.distance));

        PriorityQueue<Result> found =
                new PriorityQueue<>(
                        Comparator.comparingDouble(
                                (Result r) -> r.distance
                        ).reversed()
                );

        Node entryNode = graph.get(entryPoint);

        if (entryNode == null) {
            return new ArrayList<>();
        }

        float initialDistance =
                distance.calculate(query, entryNode.item.emb);

        visited.add(entryPoint);

        candidates.offer(new Result(entryPoint, initialDistance));
        found.offer(new Result(entryPoint, initialDistance));

        while (!candidates.isEmpty()) {

            Result current = candidates.poll();

            if (found.size() >= ef
                    && current.distance > found.peek().distance) {
                break;
            }

            Node currentNode = graph.get(current.id);

            if (currentNode == null) {
                continue;
            }

            if (layer >= currentNode.nbrs.size()) {
                continue;
            }

            for (int neighborId : currentNode.nbrs.get(layer)) {

                if (visited.contains(neighborId)) {
                    continue;
                }

                Node neighborNode = graph.get(neighborId);

                if (neighborNode == null) {
                    continue;
                }

                visited.add(neighborId);

                float neighborDistance =
                        distance.calculate(
                                query,
                                neighborNode.item.emb
                        );

                if (found.size() < ef
                        || neighborDistance < found.peek().distance) {

                    candidates.offer(
                            new Result(neighborId, neighborDistance)
                    );

                    found.offer(
                            new Result(neighborId, neighborDistance)
                    );

                    if (found.size() > ef) {
                        found.poll();
                    }
                }
            }
        }

        List<Result> results = new ArrayList<>();

        while (!found.isEmpty()) {
            results.add(found.poll());
        }

        results.sort(Comparator.comparingDouble(r -> r.distance));

        return results;
    }

    private List<Integer> selectNeighbors(
            List<Result> candidates,
            int maxM) {

        List<Integer> result = new ArrayList<>();

        int count = Math.min(candidates.size(), maxM);

        for (int i = 0; i < count; i++) {
            result.add(candidates.get(i).id);
        }

        return result;
    }

    public HNSW() {
        this(16, 200);
    }

    public HNSW(int m, int efBuild) {
        this.M = m;
        this.M0 = 2 * m;
        this.efBuild = efBuild;
        this.mL = 1.0f / (float) Math.log(m);

        // Same seed as the C++ implementation.
        this.rng = new Random(42);
    }

    public void insert(
            VectorItem item,
            DistanceMetrics.DistanceFunction distance) {

        int id = item.id;

        int level = randLevel();

        graph.put(id, new Node(item, level));

        if (entryPoint == -1) {
            entryPoint = id;
            topLayer = level;
            return;
        }

        int currentEntry = entryPoint;

        // Greedy descent through layers above the
        // new node's maximum level.
        for (int layer = topLayer; layer > level; layer--) {

            Node entryNode = graph.get(currentEntry);

            if (entryNode == null) {
                continue;
            }

            if (layer < entryNode.nbrs.size()) {

                List<Result> w =
                        searchLayer(
                                item.emb,
                                currentEntry,
                                1,
                                layer,
                                distance
                        );

                if (!w.isEmpty()) {
                    currentEntry = w.get(0).id;
                }
            }
        }

        // Connect the new node from its level down to layer 0.
        for (
                int layer = Math.min(topLayer, level);
                layer >= 0;
                layer--
        ) {

            List<Result> candidates =
                    searchLayer(
                            item.emb,
                            currentEntry,
                            efBuild,
                            layer,
                            distance
                    );

            int maxM = (layer == 0) ? M0 : M;

            List<Integer> selected =
                    selectNeighbors(candidates, maxM);

            Node newNode = graph.get(id);

            newNode.nbrs.set(layer, selected);

            // Add reciprocal connections.
            for (int neighborId : selected) {

                Node neighbor = graph.get(neighborId);

                if (neighbor == null) {
                    continue;
                }

                while (neighbor.nbrs.size() <= layer) {
                    neighbor.nbrs.add(new ArrayList<>());
                }

                List<Integer> connections =
                        neighbor.nbrs.get(layer);

                connections.add(id);

                // Prune connections if they exceed maxM.
                if (connections.size() > maxM) {

                    List<Result> distances = new ArrayList<>();

                    for (int candidateId : connections) {

                        Node candidate = graph.get(candidateId);

                        if (candidate != null) {

                            float d =
                                    distance.calculate(
                                            neighbor.item.emb,
                                            candidate.item.emb
                                    );

                            distances.add(
                                    new Result(candidateId, d)
                            );
                        }
                    }

                    distances.sort(
                            Comparator.comparingDouble(
                                    r -> r.distance
                            )
                    );

                    connections.clear();

                    int count =
                            Math.min(maxM, distances.size());

                    for (int i = 0; i < count; i++) {
                        connections.add(distances.get(i).id);
                    }
                }
            }

            if (!candidates.isEmpty()) {
                currentEntry = candidates.get(0).id;
            }
        }

        // New node becomes the entry point if it reaches
        // a higher level than the current graph.
        if (level > topLayer) {
            topLayer = level;
            entryPoint = id;
        }
    }

    public List<Result> knn(
            List<Float> query,
            int k,
            int ef,
            DistanceMetrics.DistanceFunction distance) {

        if (entryPoint == -1) {
            return new ArrayList<>();
        }

        int currentEntry = entryPoint;

        // Greedy descent from the top layer.
        for (int layer = topLayer; layer > 0; layer--) {

            Node entryNode = graph.get(currentEntry);

            if (entryNode == null) {
                continue;
            }

            if (layer < entryNode.nbrs.size()) {

                List<Result> w =
                        searchLayer(
                                query,
                                currentEntry,
                                1,
                                layer,
                                distance
                        );

                if (!w.isEmpty()) {
                    currentEntry = w.get(0).id;
                }
            }
        }

        // Full search at layer 0.
        List<Result> results =
                searchLayer(
                        query,
                        currentEntry,
                        Math.max(ef, k),
                        0,
                        distance
                );

        if (results.size() > k) {
            results = new ArrayList<>(results.subList(0, k));
        }

        return results;
    }

    public void remove(int id) {

        if (!graph.containsKey(id)) {
            return;
        }

        // Remove this node from every neighbor list.
        for (Node node : graph.values()) {

            for (List<Integer> layer : node.nbrs) {
                layer.removeIf(neighborId -> neighborId == id);
            }
        }

        // If the entry point was removed, choose another
        // remaining node, exactly as the C++ implementation does.
        if (entryPoint == id) {

            entryPoint = -1;

            for (Integer nodeId : graph.keySet()) {

                if (nodeId != id) {
                    entryPoint = nodeId;
                    break;
                }
            }
        }

        graph.remove(id);
    }

    public static class Result {

        public int id;
        public float distance;

        public Result(int id, float distance) {
            this.id = id;
            this.distance = distance;
        }
    }

    public static class GraphInfo {

        public int topLayer;
        public int nodeCount;

        public List<Integer> nodesPerLayer =
                new ArrayList<>();

        public List<Integer> edgesPerLayer =
                new ArrayList<>();

        public List<NodeView> nodes =
                new ArrayList<>();

        public List<EdgeView> edges =
                new ArrayList<>();
    }

    public static class NodeView {

        public int id;
        public String metadata;
        public String category;
        public int maxLyr;

        public NodeView(
                int id,
                String metadata,
                String category,
                int maxLyr) {

            this.id = id;
            this.metadata = metadata;
            this.category = category;
            this.maxLyr = maxLyr;
        }
    }

    public static class EdgeView {

        public int src;
        public int dst;
        public int layer;

        public EdgeView(
                int src,
                int dst,
                int layer) {

            this.src = src;
            this.dst = dst;
            this.layer = layer;
        }
    }

    public GraphInfo getInfo() {

        GraphInfo info = new GraphInfo();

        info.topLayer = topLayer;
        info.nodeCount = graph.size();

        int maxLayer =
                Math.max(topLayer + 1, 1);

        for (int i = 0; i < maxLayer; i++) {
            info.nodesPerLayer.add(0);
            info.edgesPerLayer.add(0);
        }

        for (Map.Entry<Integer, Node> entry : graph.entrySet()) {

            int id = entry.getKey();
            Node node = entry.getValue();

            info.nodes.add(
                    new NodeView(
                            id,
                            node.item.metadata,
                            node.item.category,
                            node.maxLyr
                    )
            );

            for (
                    int layer = 0;
                    layer <= node.maxLyr && layer < maxLayer;
                    layer++
            ) {

                info.nodesPerLayer.set(
                        layer,
                        info.nodesPerLayer.get(layer) + 1
                );

                if (layer < node.nbrs.size()) {

                    for (int neighborId : node.nbrs.get(layer)) {

                        // Same condition as the C++ source:
                        // only count/store one direction of each edge.
                        if (id < neighborId) {

                            info.edgesPerLayer.set(
                                    layer,
                                    info.edgesPerLayer.get(layer) + 1
                            );

                            info.edges.add(
                                    new EdgeView(
                                            id,
                                            neighborId,
                                            layer
                                    )
                            );
                        }
                    }
                }
            }
        }

        return info;
    }

    public int size() {
        return graph.size();
    }
}
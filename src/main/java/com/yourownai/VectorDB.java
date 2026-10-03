package com.yourownai;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.locks.ReentrantLock;

public class VectorDB {

    private final Map<Integer, VectorItem> store =
            new HashMap<>();

    private final BruteForce bruteForce;
    private final KDTree kdTree;
    private final HNSW hnsw;

    private final ReentrantLock mutex =
            new ReentrantLock();

    public final int dims;

    private int nextId = 1;

    public VectorDB(int dims) {
        this.dims = dims;

        this.bruteForce = new BruteForce();
        this.kdTree = new KDTree(dims);
        this.hnsw = new HNSW(16, 200);
    }

    public int insert(
            String metadata,
            String category,
            List<Float> embedding,
            DistanceMetrics.DistanceFunction distance) {

        mutex.lock();

        try {

            int id = nextId++;

            VectorItem item =
                    new VectorItem(
                            id,
                            metadata,
                            category,
                            embedding
                    );

            store.put(id, item);

            bruteForce.insert(item);
            kdTree.insert(item);
            hnsw.insert(item, distance);

            return id;

        } finally {
            mutex.unlock();
        }
    }

    public boolean remove(int id) {

        mutex.lock();

        try {

            if (!store.containsKey(id)) {
                return false;
            }

            store.remove(id);

            bruteForce.remove(id);
            hnsw.remove(id);

            kdTree.rebuild(
                    new ArrayList<>(store.values())
            );

            return true;

        } finally {
            mutex.unlock();
        }
    }

    public static class Hit {

        public int id;
        public String metadata;
        public String category;
        public List<Float> embedding;
        public float distance;

        public Hit(
                int id,
                String metadata,
                String category,
                List<Float> embedding,
                float distance) {

            this.id = id;
            this.metadata = metadata;
            this.category = category;
            this.embedding = embedding;
            this.distance = distance;
        }
    }

    public static class SearchOut {

        public List<Hit> hits =
                new ArrayList<>();

        public long microseconds;

        public String algo;
        public String metric;

        public SearchOut(
                List<Hit> hits,
                long microseconds,
                String algo,
                String metric) {

            this.hits = hits;
            this.microseconds = microseconds;
            this.algo = algo;
            this.metric = metric;
        }
    }

    public SearchOut search(
            List<Float> query,
            int k,
            String metric,
            String algo) {

        mutex.lock();

        try {

            DistanceMetrics.DistanceFunction distance =
                    DistanceMetrics.getDistanceFunction(metric);

            long start =
                    System.nanoTime();

            List<BruteForce.Result> raw;

            if ("bruteforce".equals(algo)) {

                raw =
                        bruteForce.knn(
                                query,
                                k,
                                distance
                        );

            } else if ("kdtree".equals(algo)) {

                List<KDTree.Result> kdResults =
                        kdTree.knn(
                                query,
                                k,
                                distance
                        );

                raw = new ArrayList<>();

                for (KDTree.Result result : kdResults) {

                    raw.add(
                            new BruteForce.Result(
                                    result.item,
                                    result.distance
                            )
                    );
                }

            } else {

                List<HNSW.Result> hnswResults =
                        hnsw.knn(
                                query,
                                k,
                                50,
                                distance
                        );

                raw = new ArrayList<>();

                for (HNSW.Result result : hnswResults) {

                    VectorItem item =
                            store.get(result.id);

                    if (item != null) {

                        raw.add(
                                new BruteForce.Result(
                                        item,
                                        result.distance
                                )
                        );
                    }
                }
            }

            long microseconds =
                    (System.nanoTime() - start)
                            / 1_000L;

            List<Hit> hits =
                    new ArrayList<>();

            for (BruteForce.Result result : raw) {

                VectorItem item =
                        store.get(result.item.id);

                if (item != null) {

                    hits.add(
                            new Hit(
                                    item.id,
                                    item.metadata,
                                    item.category,
                                    item.emb,
                                    result.distance
                            )
                    );
                }
            }

            return new SearchOut(
                    hits,
                    microseconds,
                    algo,
                    metric
            );

        } finally {
            mutex.unlock();
        }
    }

    public static class BenchOut {

        public long bruteForceMicroseconds;
        public long kdTreeMicroseconds;
        public long hnswMicroseconds;
        public int itemCount;

        public BenchOut(
                long bruteForceMicroseconds,
                long kdTreeMicroseconds,
                long hnswMicroseconds,
                int itemCount) {

            this.bruteForceMicroseconds =
                    bruteForceMicroseconds;

            this.kdTreeMicroseconds =
                    kdTreeMicroseconds;

            this.hnswMicroseconds =
                    hnswMicroseconds;

            this.itemCount = itemCount;
        }
    }

    public BenchOut benchmark(
            List<Float> query,
            int k,
            String metric) {

        mutex.lock();

        try {

            DistanceMetrics.DistanceFunction distance =
                    DistanceMetrics.getDistanceFunction(metric);

            long bruteForceTime =
                    timeOperation(
                            () -> bruteForce.knn(
                                    query,
                                    k,
                                    distance
                            )
                    );

            long kdTreeTime =
                    timeOperation(
                            () -> kdTree.knn(
                                    query,
                                    k,
                                    distance
                            )
                    );

            long hnswTime =
                    timeOperation(
                            () -> hnsw.knn(
                                    query,
                                    k,
                                    50,
                                    distance
                            )
                    );

            return new BenchOut(
                    bruteForceTime,
                    kdTreeTime,
                    hnswTime,
                    store.size()
            );

        } finally {
            mutex.unlock();
        }
    }

    private long timeOperation(
            Runnable operation) {

        long start =
                System.nanoTime();

        operation.run();

        return (System.nanoTime() - start)
                / 1_000L;
    }

    public List<VectorItem> all() {

        mutex.lock();

        try {

            return new ArrayList<>(
                    store.values()
            );

        } finally {
            mutex.unlock();
        }
    }

    public HNSW.GraphInfo hnswInfo() {

        mutex.lock();

        try {
            return hnsw.getInfo();

        } finally {
            mutex.unlock();
        }
    }

    public int size() {

        mutex.lock();

        try {
            return store.size();

        } finally {
            mutex.unlock();
        }
    }
}
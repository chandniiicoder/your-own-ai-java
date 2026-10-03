package com.yourownai;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.locks.ReentrantLock;

public class DocumentDB {

    private final Map<Integer, DocItem> store =
            new HashMap<>();

    private final HNSW hnsw;
    private final BruteForce bruteForce;

    private final ReentrantLock mutex =
            new ReentrantLock();

    private int nextId = 1;

    private int dims = 0;

    public DocumentDB() {
        hnsw = new HNSW(16, 200);
        bruteForce = new BruteForce();
    }

    public static class DocItem {

        public int id;
        public String title;
        public String text;
        public List<Float> emb;

        public DocItem(
                int id,
                String title,
                String text,
                List<Float> emb) {

            this.id = id;
            this.title = title;
            this.text = text;
            this.emb = emb;
        }
    }

    public int insert(
            String title,
            String text,
            List<Float> embedding) {

        mutex.lock();

        try {

            if (dims == 0) {
                dims = embedding.size();
            }

            int id = nextId++;

            DocItem item =
                    new DocItem(
                            id,
                            title,
                            text,
                            embedding
                    );

            store.put(id, item);

            VectorItem vectorItem =
                    new VectorItem(
                            id,
                            title,
                            "doc",
                            embedding
                    );

            hnsw.insert(
                    vectorItem,
                    DistanceMetrics::cosine
            );

            bruteForce.insert(vectorItem);

            return id;

        } finally {
            mutex.unlock();
        }
    }

    public List<SearchResult> search(
            List<Float> query,
            int k) {

        return search(query, k, 0.7f);
    }

    public List<SearchResult> search(
            List<Float> query,
            int k,
            float maxDistance) {

        mutex.lock();

        try {

            if (store.isEmpty()) {
                return new ArrayList<>();
            }

            List<BruteForce.Result> raw;

            if (store.size() < 10) {

                raw = bruteForce.knn(
                        query,
                        k,
                        DistanceMetrics::cosine
                );

            } else {

                List<HNSW.Result> hnswResults =
                        hnsw.knn(
                                query,
                                k,
                                50,
                                DistanceMetrics::cosine
                        );

                raw = new ArrayList<>();

                for (HNSW.Result result : hnswResults) {

                    VectorItem item =
                            findVectorItem(result.id);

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

            List<SearchResult> output =
                    new ArrayList<>();

            for (BruteForce.Result result : raw) {

                if (result.distance <= maxDistance) {

                    DocItem document =
                            store.get(result.item.id);

                    if (document != null) {

                        output.add(
                                new SearchResult(
                                        result.distance,
                                        document
                                )
                        );
                    }
                }
            }

            return output;

        } finally {
            mutex.unlock();
        }
    }

    private VectorItem findVectorItem(int id) {

        DocItem document =
                store.get(id);

        if (document == null) {
            return null;
        }

        return new VectorItem(
                document.id,
                document.title,
                "doc",
                document.emb
        );
    }

    public boolean remove(int id) {

        mutex.lock();

        try {

            if (!store.containsKey(id)) {
                return false;
            }

            store.remove(id);

            hnsw.remove(id);
            bruteForce.remove(id);

            return true;

        } finally {
            mutex.unlock();
        }
    }

    public List<DocItem> all() {

        mutex.lock();

        try {

            return new ArrayList<>(
                    store.values()
            );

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

    public int getDims() {

        mutex.lock();

        try {
            return dims;

        } finally {
            mutex.unlock();
        }
    }

    public static class SearchResult {

        public float distance;
        public DocItem document;

        public SearchResult(
                float distance,
                DocItem document) {

            this.distance = distance;
            this.document = document;
        }
    }
}
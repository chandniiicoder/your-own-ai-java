package com.yourownai;

import java.util.List;

public class App {

    private static final int DIMS = 16;

    public static void main(String[] args) {

        VectorDB db =
                new VectorDB(DIMS);

        DocumentDB docDB =
                new DocumentDB();

        OllamaClient ollama =
                new OllamaClient();

        loadDemo(db);

        boolean ollamaUp =
                ollama.isAvailable();

        System.out.println(
                "=== VectorDB Engine ==="
        );

        System.out.println(
                "http://localhost:8080"
        );

        System.out.println(
                db.size()
                        + " demo vectors | "
                        + DIMS
                        + " dims | HNSW+KD-Tree+BruteForce"
        );

        System.out.println(
                "Ollama: "
                        + (
                        ollamaUp
                                ? "ONLINE"
                                : "OFFLINE (install from ollama.com)"
                )
        );

        if (ollamaUp) {

            System.out.println(
                    "  embed model: "
                            + ollama.embedModel
                            + "  gen model: "
                            + ollama.genModel
            );
        }

        try {

            ApiServer server =
                    new ApiServer(
                            db,
                            docDB,
                            ollama
                    );

            server.start();

        } catch (Exception e) {

            System.err.println(
                    "Failed to start server: "
                            + e.getMessage()
            );

            e.printStackTrace();
        }
    }

    private static void loadDemo(
            VectorDB db) {

        DistanceMetrics.DistanceFunction dist =
                DistanceMetrics.getDistanceFunction(
                        "cosine"
                );

        // ============================================================
        // Dims 0-3: CS
        // Dims 4-7: Math
        // Dims 8-11: Food
        // Dims 12-15: Sports
        // ============================================================

        db.insert(
                "Linked List: nodes connected by pointers",
                "cs",
                List.of(
                        0.90f, 0.85f, 0.72f, 0.68f,
                        0.12f, 0.08f, 0.15f, 0.10f,
                        0.05f, 0.08f, 0.06f, 0.09f,
                        0.07f, 0.11f, 0.08f, 0.06f
                ),
                dist
        );

        db.insert(
                "Binary Search Tree: O(log n) search and insert",
                "cs",
                List.of(
                        0.88f, 0.82f, 0.78f, 0.74f,
                        0.15f, 0.10f, 0.08f, 0.12f,
                        0.06f, 0.07f, 0.08f, 0.05f,
                        0.09f, 0.06f, 0.07f, 0.10f
                ),
                dist
        );

        db.insert(
                "Dynamic Programming: memoization overlapping subproblems",
                "cs",
                List.of(
                        0.82f, 0.76f, 0.88f, 0.80f,
                        0.20f, 0.18f, 0.12f, 0.09f,
                        0.07f, 0.06f, 0.08f, 0.07f,
                        0.08f, 0.09f, 0.06f, 0.07f
                ),
                dist
        );

        db.insert(
                "Graph BFS and DFS: breadth and depth first traversal",
                "cs",
                List.of(
                        0.85f, 0.80f, 0.75f, 0.82f,
                        0.18f, 0.14f, 0.10f, 0.08f,
                        0.06f, 0.09f, 0.07f, 0.06f,
                        0.10f, 0.08f, 0.09f, 0.07f
                ),
                dist
        );

        db.insert(
                "Hash Table: O(1) lookup with collision chaining",
                "cs",
                List.of(
                        0.87f, 0.78f, 0.70f, 0.76f,
                        0.13f, 0.11f, 0.09f, 0.14f,
                        0.08f, 0.07f, 0.06f, 0.08f,
                        0.07f, 0.10f, 0.08f, 0.09f
                ),
                dist
        );

        db.insert(
                "Calculus: derivatives integrals and limits",
                "math",
                List.of(
                        0.12f, 0.15f, 0.18f, 0.10f,
                        0.91f, 0.86f, 0.78f, 0.72f,
                        0.08f, 0.06f, 0.07f, 0.09f,
                        0.07f, 0.08f, 0.06f, 0.10f
                ),
                dist
        );

        db.insert(
                "Linear Algebra: matrices eigenvalues eigenvectors",
                "math",
                List.of(
                        0.20f, 0.18f, 0.15f, 0.12f,
                        0.88f, 0.90f, 0.82f, 0.76f,
                        0.09f, 0.07f, 0.08f, 0.06f,
                        0.10f, 0.07f, 0.08f, 0.09f
                ),
                dist
        );

        db.insert(
                "Probability: distributions random variables Bayes theorem",
                "math",
                List.of(
                        0.15f, 0.12f, 0.20f, 0.18f,
                        0.84f, 0.80f, 0.88f, 0.82f,
                        0.07f, 0.08f, 0.06f, 0.10f,
                        0.09f, 0.06f, 0.09f, 0.08f
                ),
                dist
        );

        db.insert(
                "Number Theory: primes modular arithmetic RSA cryptography",
                "math",
                List.of(
                        0.22f, 0.16f, 0.14f, 0.20f,
                        0.80f, 0.85f, 0.76f, 0.90f,
                        0.08f, 0.09f, 0.07f, 0.06f,
                        0.08f, 0.10f, 0.07f, 0.06f
                ),
                dist
        );

        db.insert(
                "Combinatorics: permutations combinations generating functions",
                "math",
                List.of(
                        0.18f, 0.20f, 0.16f, 0.14f,
                        0.86f, 0.78f, 0.84f, 0.80f,
                        0.06f, 0.07f, 0.09f, 0.08f,
                        0.06f, 0.09f, 0.10f, 0.07f
                ),
                dist
        );

        db.insert(
                "Neapolitan Pizza: wood-fired dough San Marzano tomatoes",
                "food",
                List.of(
                        0.08f, 0.06f, 0.09f, 0.07f,
                        0.07f, 0.08f, 0.06f, 0.09f,
                        0.90f, 0.86f, 0.78f, 0.72f,
                        0.08f, 0.06f, 0.09f, 0.07f
                ),
                dist
        );

        db.insert(
                "Sushi: vinegared rice raw fish and nori rolls",
                "food",
                List.of(
                        0.06f, 0.08f, 0.07f, 0.09f,
                        0.09f, 0.06f, 0.08f, 0.07f,
                        0.86f, 0.90f, 0.82f, 0.76f,
                        0.07f, 0.09f, 0.06f, 0.08f
                ),
                dist
        );

        db.insert(
                "Ramen: noodle soup with chashu pork and soft-boiled eggs",
                "food",
                List.of(
                        0.09f, 0.07f, 0.06f, 0.08f,
                        0.08f, 0.09f, 0.07f, 0.06f,
                        0.82f, 0.78f, 0.90f, 0.84f,
                        0.09f, 0.07f, 0.08f, 0.06f
                ),
                dist
        );

        db.insert(
                "Tacos: corn tortillas with carnitas salsa and cilantro",
                "food",
                List.of(
                        0.07f, 0.09f, 0.08f, 0.06f,
                        0.06f, 0.07f, 0.09f, 0.08f,
                        0.78f, 0.82f, 0.86f, 0.90f,
                        0.06f, 0.08f, 0.07f, 0.09f
                ),
                dist
        );

        db.insert(
                "Croissant: laminated pastry with buttery flaky layers",
                "food",
                List.of(
                        0.06f, 0.07f, 0.10f, 0.09f,
                        0.10f, 0.06f, 0.07f, 0.10f,
                        0.85f, 0.80f, 0.76f, 0.82f,
                        0.09f, 0.07f, 0.10f, 0.06f
                ),
                dist
        );

        db.insert(
                "Basketball: fast-paced shooting dribbling slam dunks",
                "sports",
                List.of(
                        0.09f, 0.07f, 0.08f, 0.10f,
                        0.08f, 0.09f, 0.07f, 0.06f,
                        0.08f, 0.07f, 0.09f, 0.06f,
                        0.91f, 0.85f, 0.78f, 0.72f
                ),
                dist
        );

        db.insert(
                "Football: tackles touchdowns field goals and strategy",
                "sports",
                List.of(
                        0.07f, 0.09f, 0.06f, 0.08f,
                        0.09f, 0.07f, 0.10f, 0.08f,
                        0.07f, 0.09f, 0.08f, 0.07f,
                        0.87f, 0.89f, 0.82f, 0.76f
                ),
                dist
        );

        db.insert(
                "Tennis: racket volleys groundstrokes and Wimbledon serves",
                "sports",
                List.of(
                        0.08f, 0.06f, 0.09f, 0.07f,
                        0.07f, 0.08f, 0.06f, 0.09f,
                        0.09f, 0.06f, 0.07f, 0.08f,
                        0.83f, 0.80f, 0.88f, 0.82f
                ),
                dist
        );

        db.insert(
                "Chess: openings endgames tactics strategic board game",
                "sports",
                List.of(
                        0.25f, 0.20f, 0.22f, 0.18f,
                        0.22f, 0.18f, 0.20f, 0.15f,
                        0.06f, 0.08f, 0.07f, 0.09f,
                        0.80f, 0.84f, 0.78f, 0.90f
                ),
                dist
        );

        db.insert(
                "Swimming: butterfly freestyle backstroke Olympic competition",
                "sports",
                List.of(
                        0.06f, 0.08f, 0.07f, 0.09f,
                        0.08f, 0.06f, 0.09f, 0.07f,
                        0.10f, 0.08f, 0.06f, 0.07f,
                        0.85f, 0.82f, 0.86f, 0.80f
                ),
                dist
        );
    }
}
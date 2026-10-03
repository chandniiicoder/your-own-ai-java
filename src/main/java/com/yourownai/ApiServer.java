package com.yourownai;

import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;

import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.net.URLDecoder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

public class ApiServer {

    private static final int DIMS = 16;
    private static final int PORT = 8080;

    private final VectorDB db;
    private final DocumentDB docDB;
    private final OllamaClient ollama;

    private HttpServer server;

    public ApiServer(
            VectorDB db,
            DocumentDB docDB,
            OllamaClient ollama) {

        this.db = db;
        this.docDB = docDB;
        this.ollama = ollama;
    }

    public void start() throws IOException {

        server = HttpServer.create(
                new InetSocketAddress("0.0.0.0", PORT),
                0
        );

        server.createContext(
                "/",
                this::handleRequest
        );

        server.setExecutor(null);
        server.start();

        System.out.println("http://localhost:8080");
    }

    private void handleRequest(
            HttpExchange exchange) {

        try {

            addCors(exchange);

            String method =
                    exchange.getRequestMethod();

            String path =
                    exchange.getRequestURI().getPath();

            if ("OPTIONS".equalsIgnoreCase(method)) {
                send(exchange, 204, "");
                return;
            }

            if ("GET".equals(method)
                    && "/".equals(path)) {
                serveIndex(exchange);
                return;
            }

            if ("GET".equals(method)
                    && "/search".equals(path)) {
                handleSearch(exchange);
                return;
            }

            if ("POST".equals(method)
                    && "/insert".equals(path)) {
                handleInsert(exchange);
                return;
            }

            if ("DELETE".equals(method)
                    && path.matches("/delete/\\d+")) {
                handleDelete(exchange);
                return;
            }

            if ("GET".equals(method)
                    && "/items".equals(path)) {
                handleItems(exchange);
                return;
            }

            if ("GET".equals(method)
                    && "/benchmark".equals(path)) {
                handleBenchmark(exchange);
                return;
            }

            if ("GET".equals(method)
                    && "/hnsw-info".equals(path)) {
                handleHnswInfo(exchange);
                return;
            }

            if ("POST".equals(method)
                    && "/doc/insert".equals(path)) {
                handleDocumentInsert(exchange);
                return;
            }

            if ("DELETE".equals(method)
                    && path.matches("/doc/delete/\\d+")) {
                handleDocumentDelete(exchange);
                return;
            }

            if ("GET".equals(method)
                    && "/doc/list".equals(path)) {
                handleDocumentList(exchange);
                return;
            }

            if ("POST".equals(method)
                    && "/doc/search".equals(path)) {
                handleDocumentSearch(exchange);
                return;
            }

            if ("POST".equals(method)
                    && "/doc/ask".equals(path)) {
                handleDocumentAsk(exchange);
                return;
            }

            if ("GET".equals(method)
                    && "/status".equals(path)) {
                handleStatus(exchange);
                return;
            }

            if ("GET".equals(method)
                    && "/stats".equals(path)) {
                handleStats(exchange);
                return;
            }

            sendJson(
                    exchange,
                    404,
                    "{\"error\":\"not found\"}"
            );

        } catch (Exception e) {

            try {

                sendJson(
                        exchange,
                        500,
                        "{\"error\":\""
                                + escapeJson(
                                e.getMessage() == null
                                        ? "server error"
                                        : e.getMessage()
                        )
                                + "\"}"
                );

            } catch (Exception ignored) {
            }
        }
    }

    private void handleSearch(
            HttpExchange exchange)
            throws IOException {

        Map<String, String> params =
                queryParams(exchange);

        List<Float> query =
                parseVec(
                        params.getOrDefault(
                                "v",
                                ""
                        )
                );

        if (query.size() != DIMS) {

            sendJson(
                    exchange,
                    200,
                    "{\"error\":\"need "
                            + DIMS
                            + "D vector\"}"
            );

            return;
        }

        int k =
                parseInt(
                        params.get("k"),
                        5
                );

        String metric =
                params.getOrDefault(
                        "metric",
                        "cosine"
                );

        String algo =
                params.getOrDefault(
                        "algo",
                        "hnsw"
                );

        VectorDB.SearchOut result =
                db.search(
                        query,
                        k,
                        metric,
                        algo
                );

        StringBuilder json =
                new StringBuilder();

        json.append("{\"results\":[");

        for (int i = 0;
             i < result.hits.size();
             i++) {

            if (i > 0) {
                json.append(',');
            }

            VectorDB.Hit hit =
                    result.hits.get(i);

            json.append("{")
                    .append("\"id\":")
                    .append(hit.id)
                    .append(",\"metadata\":")
                    .append(jsonString(hit.metadata))
                    .append(",\"category\":")
                    .append(jsonString(hit.category))
                    .append(",\"distance\":")
                    .append(String.format(
                            java.util.Locale.US,
                            "%.6f",
                            hit.distance
                    ))
                    .append(",\"embedding\":")
                    .append(jsonVector(hit.embedding))
                    .append("}");
        }

        json.append("],")
                .append("\"latencyUs\":")
                .append(result.microseconds)
                .append(",\"algo\":")
                .append(jsonString(result.algo))
                .append(",\"metric\":")
                .append(jsonString(result.metric))
                .append("}");

        sendJson(
                exchange,
                200,
                json.toString()
        );
    }

    private void handleInsert(
            HttpExchange exchange)
            throws IOException {

        String body =
                readBody(exchange);

        String metadata =
                extractString(
                        body,
                        "metadata"
                );

        String category =
                extractString(
                        body,
                        "category"
                );

        List<Float> embedding =
                extractArray(
                        body,
                        "embedding"
                );

        if (metadata.isEmpty()
                || embedding.isEmpty()
                || embedding.size() != DIMS) {

            sendJson(
                    exchange,
                    200,
                    "{\"error\":\"invalid body\"}"
            );

            return;
        }

        int id =
                db.insert(
                        metadata,
                        category,
                        embedding,
                        DistanceMetrics::cosine
                );

        sendJson(
                exchange,
                200,
                "{\"id\":" + id + "}"
        );
    }

    private void handleDelete(
            HttpExchange exchange)
            throws IOException {

        String path =
                exchange.getRequestURI()
                        .getPath();

        int id =
                Integer.parseInt(
                        path.substring(
                                "/delete/".length()
                        )
                );

        boolean ok =
                db.remove(id);

        sendJson(
                exchange,
                200,
                "{\"ok\":"
                        + ok
                        + "}"
        );
    }

    private void handleItems(
            HttpExchange exchange)
            throws IOException {

        List<VectorItem> items =
                db.all();

        StringBuilder json =
                new StringBuilder("[");

        for (int i = 0;
             i < items.size();
             i++) {

            if (i > 0) {
                json.append(',');
            }

            VectorItem item =
                    items.get(i);

            json.append("{")
                    .append("\"id\":")
                    .append(item.id)
                    .append(",\"metadata\":")
                    .append(jsonString(item.metadata))
                    .append(",\"category\":")
                    .append(jsonString(item.category))
                    .append(",\"embedding\":")
                    .append(jsonVector(item.emb))
                    .append("}");
        }

        json.append("]");

        sendJson(
                exchange,
                200,
                json.toString()
        );
    }

    private void handleBenchmark(
            HttpExchange exchange)
            throws IOException {

        Map<String, String> params =
                queryParams(exchange);

        List<Float> query =
                parseVec(
                        params.getOrDefault(
                                "v",
                                ""
                        )
                );

        if (query.size() != DIMS) {

            sendJson(
                    exchange,
                    200,
                    "{\"error\":\"need "
                            + DIMS
                            + "D vector\"}"
            );

            return;
        }

        int k =
                parseInt(
                        params.get("k"),
                        5
                );

        String metric =
                params.getOrDefault(
                        "metric",
                        "cosine"
                );

        VectorDB.BenchOut result =
                db.benchmark(
                        query,
                        k,
                        metric
                );

        String json =
                "{\"bruteforceUs\":"
                        + result.bruteForceMicroseconds
                        + ",\"kdtreeUs\":"
                        + result.kdTreeMicroseconds
                        + ",\"hnswUs\":"
                        + result.hnswMicroseconds
                        + ",\"itemCount\":"
                        + result.itemCount
                        + "}";

        sendJson(
                exchange,
                200,
                json
        );
    }

    private void handleHnswInfo(
            HttpExchange exchange)
            throws IOException {

        HNSW.GraphInfo info =
                db.hnswInfo();

        StringBuilder json =
                new StringBuilder();

        json.append("{")
                .append("\"topLayer\":")
                .append(info.topLayer)
                .append(",\"nodeCount\":")
                .append(info.nodeCount)
                .append(",\"nodesPerLayer\":")
                .append(jsonIntList(
                        info.nodesPerLayer
                ))
                .append(",\"edgesPerLayer\":")
                .append(jsonIntList(
                        info.edgesPerLayer
                ))
                .append(",\"nodes\":[");

        for (int i = 0;
             i < info.nodes.size();
             i++) {

            if (i > 0) {
                json.append(',');
            }

            HNSW.NodeView node =
                    info.nodes.get(i);

            json.append("{")
                    .append("\"id\":")
                    .append(node.id)
                    .append(",\"metadata\":")
                    .append(jsonString(
                            node.metadata
                    ))
                    .append(",\"category\":")
                    .append(jsonString(
                            node.category
                    ))
                    .append(",\"maxLyr\":")
                    .append(node.maxLyr)
                    .append("}");
        }

        json.append("],\"edges\":[");

        for (int i = 0;
             i < info.edges.size();
             i++) {

            if (i > 0) {
                json.append(',');
            }

            HNSW.EdgeView edge =
                    info.edges.get(i);

            json.append("{")
                    .append("\"src\":")
                    .append(edge.src)
                    .append(",\"dst\":")
                    .append(edge.dst)
                    .append(",\"lyr\":")
                    .append(edge.layer)
                    .append("}");
        }

        json.append("]}");

        sendJson(
                exchange,
                200,
                json.toString()
        );
    }

    private void handleDocumentInsert(
            HttpExchange exchange)
            throws IOException {

        String body =
                readBody(exchange);

        String title =
                extractString(
                        body,
                        "title"
                );

        String text =
                extractString(
                        body,
                        "text"
                );

        if (title.isEmpty()
                || text.isEmpty()) {

            sendJson(
                    exchange,
                    200,
                    "{\"error\":\"need title and text\"}"
            );

            return;
        }

        List<String> chunks =
                chunkText(
                        text,
                        250,
                        30
                );

        List<Integer> ids =
                new ArrayList<>();

        for (int i = 0;
             i < chunks.size();
             i++) {

            List<Float> embedding =
                    ollama.embed(
                            chunks.get(i)
                    );

            if (embedding.isEmpty()) {

                sendJson(
                        exchange,
                        200,
                        "{\"error\":\"Ollama unavailable. "
                                + "Install from https://ollama.com then run: "
                                + "ollama pull nomic-embed-text && "
                                + "ollama pull llama3.2\"}"
                );

                return;
            }

            String chunkTitle =
                    chunks.size() > 1
                            ? title
                            + " ["
                            + (i + 1)
                            + "/"
                            + chunks.size()
                            + "]"
                            : title;

            ids.add(
                    docDB.insert(
                            chunkTitle,
                            chunks.get(i),
                            embedding
                    )
            );
        }

        StringBuilder json =
                new StringBuilder();

        json.append("{\"ids\":[");

        for (int i = 0;
             i < ids.size();
             i++) {

            if (i > 0) {
                json.append(',');
            }

            json.append(ids.get(i));
        }

        json.append("],\"chunks\":")
                .append(chunks.size())
                .append(",\"dims\":")
                .append(docDB.getDims())
                .append("}");

        sendJson(
                exchange,
                200,
                json.toString()
        );
    }

    private void handleDocumentDelete(
            HttpExchange exchange)
            throws IOException {

        String path =
                exchange.getRequestURI()
                        .getPath();

        int id =
                Integer.parseInt(
                        path.substring(
                                "/doc/delete/".length()
                        )
                );

        boolean ok =
                docDB.remove(id);

        sendJson(
                exchange,
                200,
                "{\"ok\":"
                        + ok
                        + "}"
        );
    }

    private void handleDocumentList(
            HttpExchange exchange)
            throws IOException {

        List<DocumentDB.DocItem> docs =
                docDB.all();

        StringBuilder json =
                new StringBuilder("[");

        for (int i = 0;
             i < docs.size();
             i++) {

            if (i > 0) {
                json.append(',');
            }

            DocumentDB.DocItem doc =
                    docs.get(i);

            String preview =
                    doc.text.length() > 120
                            ? doc.text.substring(0, 120) + "…"
                            : doc.text;

            int words =
                    doc.text.trim().isEmpty()
                            ? 0
                            : doc.text.trim()
                                .split("\\s+")
                                .length;

            json.append("{")
                    .append("\"id\":")
                    .append(doc.id)
                    .append(",\"title\":")
                    .append(jsonString(doc.title))
                    .append(",\"preview\":")
                    .append(jsonString(preview))
                    .append(",\"words\":")
                    .append(words)
                    .append("}");
        }

        json.append("]");

        sendJson(
                exchange,
                200,
                json.toString()
        );
    }

    private void handleDocumentSearch(
            HttpExchange exchange)
            throws IOException {

        String body =
                readBody(exchange);

        String question =
                extractString(
                        body,
                        "question"
                );

        int k =
                parseInt(
                        extractString(
                                body,
                                "k"
                        ),
                        3
                );

        if (question.isEmpty()) {

            sendJson(
                    exchange,
                    200,
                    "{\"error\":\"need question\"}"
            );

            return;
        }

        List<Float> queryEmbedding =
                ollama.embed(question);

        if (queryEmbedding.isEmpty()) {

            sendJson(
                    exchange,
                    200,
                    "{\"error\":\"Ollama unavailable\"}"
            );

            return;
        }

        List<DocumentDB.SearchResult> hits =
                docDB.search(
                        queryEmbedding,
                        k
                );

        StringBuilder json =
                new StringBuilder();

        json.append("{\"contexts\":[");

        for (int i = 0;
             i < hits.size();
             i++) {

            if (i > 0) {
                json.append(',');
            }

            DocumentDB.SearchResult hit =
                    hits.get(i);

            json.append("{")
                    .append("\"id\":")
                    .append(hit.document.id)
                    .append(",\"title\":")
                    .append(jsonString(
                            hit.document.title
                    ))
                    .append(",\"distance\":")
                    .append(String.format(
                            java.util.Locale.US,
                            "%.4f",
                            hit.distance
                    ))
                    .append("}");
        }

        json.append("]}");

        sendJson(
                exchange,
                200,
                json.toString()
        );
    }

    private void handleDocumentAsk(
            HttpExchange exchange)
            throws IOException {

        String body =
                readBody(exchange);

        String question =
                extractString(
                        body,
                        "question"
                );

        int k =
                parseInt(
                        extractString(
                                body,
                                "k"
                        ),
                        3
                );

        if (question.isEmpty()) {

            sendJson(
                    exchange,
                    200,
                    "{\"error\":\"need question\"}"
            );

            return;
        }

        List<Float> queryEmbedding =
                ollama.embed(question);

        if (queryEmbedding.isEmpty()) {

            sendJson(
                    exchange,
                    200,
                    "{\"error\":\"Ollama unavailable\"}"
            );

            return;
        }

        List<DocumentDB.SearchResult> hits =
                docDB.search(
                        queryEmbedding,
                        k
                );

        StringBuilder context =
                new StringBuilder();

        for (int i = 0;
             i < hits.size();
             i++) {

            DocumentDB.SearchResult hit =
                    hits.get(i);

            context.append("[")
                    .append(i + 1)
                    .append("] ")
                    .append(hit.document.title)
                    .append(":\n")
                    .append(hit.document.text)
                    .append("\n\n");
        }

        String prompt =
                "You are a helpful assistant. "
                        + "Answer the user's question directly. "
                        + "Use the provided context if it contains "
                        + "relevant information. "
                        + "If it doesn't, just use your own general knowledge. "
                        + "IMPORTANT: Do NOT mention the 'context', "
                        + "'provided text', or say things like "
                        + "'the context doesn't mention'. "
                        + "Just answer the question naturally.\n\n"
                        + "Context:\n"
                        + context
                        + "Question: "
                        + question
                        + "\n\nAnswer:";

        String answer =
                ollama.generate(prompt);

        StringBuilder json =
                new StringBuilder();

        json.append("{")
                .append("\"answer\":")
                .append(jsonString(answer))
                .append(",\"model\":")
                .append(jsonString(
                        ollama.genModel
                ))
                .append(",\"contexts\":[");

        for (int i = 0;
             i < hits.size();
             i++) {

            if (i > 0) {
                json.append(',');
            }

            DocumentDB.SearchResult hit =
                    hits.get(i);

            json.append("{")
                    .append("\"id\":")
                    .append(hit.document.id)
                    .append(",\"title\":")
                    .append(jsonString(
                            hit.document.title
                    ))
                    .append(",\"text\":")
                    .append(jsonString(
                            hit.document.text
                    ))
                    .append(",\"distance\":")
                    .append(String.format(
                            java.util.Locale.US,
                            "%.4f",
                            hit.distance
                    ))
                    .append("}");
        }

        json.append("],\"docCount\":")
                .append(docDB.size())
                .append("}");

        sendJson(
                exchange,
                200,
                json.toString()
        );
    }

    private void handleStatus(
            HttpExchange exchange)
            throws IOException {

        boolean available =
                ollama.isAvailable();

        String json =
                "{\"ollamaAvailable\":"
                        + available
                        + ",\"embedModel\":"
                        + jsonString(
                        ollama.embedModel
                )
                        + ",\"genModel\":"
                        + jsonString(
                        ollama.genModel
                )
                        + ",\"docCount\":"
                        + docDB.size()
                        + ",\"docDims\":"
                        + docDB.getDims()
                        + ",\"demoDims\":"
                        + DIMS
                        + ",\"demoCount\":"
                        + db.size()
                        + "}";

        sendJson(
                exchange,
                200,
                json
        );
    }

    private void handleStats(
            HttpExchange exchange)
            throws IOException {

        String json =
                "{\"count\":"
                        + db.size()
                        + ",\"dims\":"
                        + DIMS
                        + ",\"algorithms\":["
                        + "\"bruteforce\","
                        + "\"kdtree\","
                        + "\"hnsw\""
                        + "],\"metrics\":["
                        + "\"euclidean\","
                        + "\"cosine\","
                        + "\"manhattan\""
                        + "]}";

        sendJson(
                exchange,
                200,
                json
        );
    }

    private void serveIndex(
            HttpExchange exchange)
            throws IOException {

        Path path =
                Paths.get(
                        "src",
                        "main",
                        "resources",
                        "static",
                        "index.html"
                );

        if (!Files.exists(path)) {

            send(
                    exchange,
                    404,
                    "index.html not found"
            );

            return;
        }

        byte[] content =
                Files.readAllBytes(path);

        exchange.getResponseHeaders()
                .set(
                        "Content-Type",
                        "text/html; charset=UTF-8"
                );

        exchange.sendResponseHeaders(
                200,
                content.length
        );

        try (OutputStream output =
                     exchange.getResponseBody()) {

            output.write(content);
        }
    }

    private String readBody(
            HttpExchange exchange)
            throws IOException {

        try (InputStream input =
                     exchange.getRequestBody()) {

            return new String(
                    input.readAllBytes(),
                    StandardCharsets.UTF_8
            );
        }
    }

    private void addCors(
            HttpExchange exchange) {

        exchange.getResponseHeaders()
                .set(
                        "Access-Control-Allow-Origin",
                        "*"
                );

        exchange.getResponseHeaders()
                .set(
                        "Access-Control-Allow-Methods",
                        "GET, POST, DELETE, OPTIONS"
                );

        exchange.getResponseHeaders()
                .set(
                        "Access-Control-Allow-Headers",
                        "Content-Type"
                );
    }

    private void sendJson(
            HttpExchange exchange,
            int status,
            String body)
            throws IOException {

        exchange.getResponseHeaders()
                .set(
                        "Content-Type",
                        "application/json; charset=UTF-8"
                );

        send(
                exchange,
                status,
                body
        );
    }

    private void send(
            HttpExchange exchange,
            int status,
            String body)
            throws IOException {

        byte[] bytes =
                body.getBytes(
                        StandardCharsets.UTF_8
                );

        exchange.sendResponseHeaders(
                status,
                bytes.length
        );

        try (OutputStream output =
                     exchange.getResponseBody()) {

            output.write(bytes);
        }
    }

    private Map<String, String> queryParams(
            HttpExchange exchange) {

        Map<String, String> params =
                new HashMap<>();

        String query =
                exchange.getRequestURI()
                        .getRawQuery();

        if (query == null
                || query.isEmpty()) {

            return params;
        }

        for (String part :
                query.split("&")) {

            String[] pieces =
                    part.split(
                            "=",
                            2
                    );

            String key =
                    urlDecode(
                            pieces[0]
                    );

            String value =
                    pieces.length > 1
                            ? urlDecode(
                            pieces[1]
                    )
                            : "";

            params.put(
                    key,
                    value
            );
        }

        return params;
    }

    private String urlDecode(
            String value) {

        try {

            return URLDecoder.decode(
                    value,
                    StandardCharsets.UTF_8
            );

        } catch (Exception e) {

            return value;
        }
    }

    private int parseInt(
            String value,
            int defaultValue) {

        if (value == null
                || value.isEmpty()) {

            return defaultValue;
        }

        try {

            return Integer.parseInt(value);

        } catch (NumberFormatException e) {

            return defaultValue;
        }
    }

    private List<Float> parseVec(
            String value) {

        List<Float> result =
                new ArrayList<>();

        if (value == null
                || value.isEmpty()) {

            return result;
        }

        for (String part :
                value.split(",")) {

            try {

                result.add(
                        Float.parseFloat(
                                part.trim()
                        )
                );

            } catch (NumberFormatException ignored) {
            }
        }

        return result;
    }

    private String extractString(
            String body,
            String key) {

        String marker =
                "\"" + key + "\"";

        int position =
                body.indexOf(marker);

        if (position < 0) {
            return "";
        }

        position =
                body.indexOf(
                        ':',
                        position
                );

        if (position < 0) {
            return "";
        }

        position++;

        while (position < body.length()
                && Character.isWhitespace(
                body.charAt(position))) {

            position++;
        }

        if (position >= body.length()
                || body.charAt(position) != '"') {

            return "";
        }

        position++;

        StringBuilder result =
                new StringBuilder();

        while (position < body.length()) {

            char c =
                    body.charAt(position);

            if (c == '"') {
                break;
            }

            if (c == '\\'
                    && position + 1 < body.length()) {

                position++;

                char escaped =
                        body.charAt(position);

                switch (escaped) {

                    case '"':
                        result.append('"');
                        break;

                    case '\\':
                        result.append('\\');
                        break;

                    case 'n':
                        result.append('\n');
                        break;

                    case 'r':
                        result.append('\r');
                        break;

                    case 't':
                        result.append('\t');
                        break;

                    default:
                        result.append(escaped);
                        break;
                }

            } else {

                result.append(c);
            }

            position++;
        }

        return result.toString();
    }

    private List<Float> extractArray(
            String body,
            String key) {

        String marker =
                "\"" + key + "\"";

        int position =
                body.indexOf(marker);

        if (position < 0) {
            return new ArrayList<>();
        }

        position =
                body.indexOf(
                        '[',
                        position
                );

        if (position < 0) {
            return new ArrayList<>();
        }

        int end =
                body.indexOf(
                        ']',
                        position
                );

        if (end < 0) {
            return new ArrayList<>();
        }

        return parseVec(
                body.substring(
                        position + 1,
                        end
                )
        );
    }

    private String jsonString(
            String value) {

        if (value == null) {
            return "\"\"";
        }

        StringBuilder result =
                new StringBuilder("\"");

        for (char c :
                value.toCharArray()) {

            switch (c) {

                case '"':
                    result.append("\\\"");
                    break;

                case '\\':
                    result.append("\\\\");
                    break;

                case '\n':
                    result.append("\\n");
                    break;

                case '\r':
                    result.append("\\r");
                    break;

                case '\t':
                    result.append("\\t");
                    break;

                default:
                    result.append(c);
                    break;
            }
        }

        result.append('"');

        return result.toString();
    }

    private String escapeJson(
            String value) {

        if (value == null) {
            return "";
        }

        return value
                .replace("\\", "\\\\")
                .replace("\"", "\\\"")
                .replace("\n", "\\n")
                .replace("\r", "\\r")
                .replace("\t", "\\t");
    }

    private String jsonVector(
            List<Float> vector) {

        StringBuilder result =
                new StringBuilder("[");

        for (int i = 0;
             i < vector.size();
             i++) {

            if (i > 0) {
                result.append(',');
            }

            result.append(
                    String.format(
                            java.util.Locale.US,
                            "%.4f",
                            vector.get(i)
                    )
            );
        }

        result.append(']');

        return result.toString();
    }

    private String jsonIntList(
            List<Integer> values) {

        StringBuilder result =
                new StringBuilder("[");

        for (int i = 0;
             i < values.size();
             i++) {

            if (i > 0) {
                result.append(',');
            }

            result.append(
                    values.get(i)
            );
        }

        result.append(']');

        return result.toString();
    }

    private List<String> chunkText(
            String text,
            int chunkWords,
            int overlapWords) {

        String trimmed =
                text.trim();

        if (trimmed.isEmpty()) {
            return new ArrayList<>();
        }

        String[] words =
                trimmed.split("\\s+");

        if (words.length <= chunkWords) {
            return List.of(text);
        }

        List<String> chunks =
                new ArrayList<>();

        int step =
                chunkWords - overlapWords;

        for (int start = 0;
             start < words.length;
             start += step) {

            int end =
                    Math.min(
                            start + chunkWords,
                            words.length
                    );

            StringBuilder chunk =
                    new StringBuilder();

            for (int j = start;
                 j < end;
                 j++) {

                if (j > start) {
                    chunk.append(' ');
                }

                chunk.append(words[j]);
            }

            chunks.add(
                    chunk.toString()
            );

            if (end == words.length) {
                break;
            }
        }

        return chunks;
    }
}
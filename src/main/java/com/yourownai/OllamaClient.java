package com.yourownai;

import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;

public class OllamaClient {

    private final String host;
    private final int port;

    private final HttpClient client;

    public String embedModel = "nomic-embed-text";
    public String genModel = "llama3.2";

    public OllamaClient() {
        this("127.0.0.1", 11434);
    }

    public OllamaClient(String host, int port) {
        this.host = host;
        this.port = port;

        this.client =
                HttpClient.newBuilder()
                        .connectTimeout(
                                Duration.ofSeconds(3)
                        )
                        .build();
    }

    private String escapeJson(String text) {

        StringBuilder result =
                new StringBuilder();

        for (char c : text.toCharArray()) {

            if (c == '"') {
                result.append("\\\"");
            } else if (c == '\\') {
                result.append("\\\\");
            } else if (c == '\n') {
                result.append("\\n");
            } else if (c == '\r') {
                result.append("\\r");
            } else if (c == '\t') {
                result.append("\\t");
            } else {
                result.append(c);
            }
        }

        return result.toString();
    }

    private List<Float> parseEmbedding(
            String body) {

        int start =
                body.indexOf("\"embedding\"");

        if (start == -1) {
            return new ArrayList<>();
        }

        start =
                body.indexOf('[', start);

        if (start == -1) {
            return new ArrayList<>();
        }

        int end = start + 1;
        int depth = 1;

        while (
                end < body.length()
                        && depth > 0) {

            char c = body.charAt(end);

            if (c == '[') {
                depth++;
            } else if (c == ']') {
                depth--;
            }

            end++;
        }

        if (depth != 0) {
            return new ArrayList<>();
        }

        String values =
                body.substring(
                        start + 1,
                        end - 1
                );

        List<Float> result =
                new ArrayList<>();

        if (values.trim().isEmpty()) {
            return result;
        }

        String[] parts =
                values.split(",");

        for (String part : parts) {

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

    private String parseResponse(
            String body) {

        int position =
                body.indexOf("\"response\"");

        if (position == -1) {
            return "";
        }

        position =
                body.indexOf(':', position);

        if (position == -1) {
            return "";
        }

        position++;

        while (
                position < body.length()
                        && Character.isWhitespace(
                                body.charAt(position))) {

            position++;
        }

        if (
                position >= body.length()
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

    public boolean isAvailable() {

        try {

            HttpRequest request =
                    HttpRequest.newBuilder()
                            .uri(
                                    URI.create(
                                            "http://"
                                                    + host
                                                    + ":"
                                                    + port
                                                    + "/api/tags"
                                    )
                            )
                            .timeout(
                                    Duration.ofSeconds(2)
                            )
                            .GET()
                            .build();

            HttpResponse<String> response =
                    client.send(
                            request,
                            HttpResponse.BodyHandlers.ofString()
                    );

            return response.statusCode() == 200;

        } catch (Exception e) {

            return false;
        }
    }

    public List<Float> embed(
            String text) {

        try {

            String body =
                    "{\"model\":\""
                            + escapeJson(embedModel)
                            + "\",\"prompt\":\""
                            + escapeJson(text)
                            + "\"}";

            HttpRequest request =
                    HttpRequest.newBuilder()
                            .uri(
                                    URI.create(
                                            "http://"
                                                    + host
                                                    + ":"
                                                    + port
                                                    + "/api/embeddings"
                                    )
                            )
                            .timeout(
                                    Duration.ofSeconds(30)
                            )
                            .header(
                                    "Content-Type",
                                    "application/json"
                            )
                            .POST(
                                    HttpRequest.BodyPublishers
                                            .ofString(body)
                            )
                            .build();

            HttpResponse<String> response =
                    client.send(
                            request,
                            HttpResponse.BodyHandlers.ofString()
                    );

            if (response.statusCode() != 200) {
                return new ArrayList<>();
            }

            return parseEmbedding(
                    response.body()
            );

        } catch (Exception e) {

            return new ArrayList<>();
        }
    }

    public String generate(
            String prompt) {

        try {

            String body =
                    "{\"model\":\""
                            + escapeJson(genModel)
                            + "\","
                            + "\"prompt\":\""
                            + escapeJson(prompt)
                            + "\","
                            + "\"stream\":false}";

            HttpRequest request =
                    HttpRequest.newBuilder()
                            .uri(
                                    URI.create(
                                            "http://"
                                                    + host
                                                    + ":"
                                                    + port
                                                    + "/api/generate"
                                    )
                            )
                            .timeout(
                                    Duration.ofSeconds(180)
                            )
                            .header(
                                    "Content-Type",
                                    "application/json"
                            )
                            .POST(
                                    HttpRequest.BodyPublishers
                                            .ofString(body)
                            )
                            .build();

            HttpResponse<String> response =
                    client.send(
                            request,
                            HttpResponse.BodyHandlers.ofString()
                    );

            if (response.statusCode() != 200) {

                return "ERROR: Ollama unavailable. Run: ollama serve";
            }

            return parseResponse(
                    response.body()
            );

        } catch (Exception e) {

            return "ERROR: Ollama unavailable. Run: ollama serve";
        }
    }
}
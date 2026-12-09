
import { test, before, after } from "node:test";
import assert from "node:assert/strict";
import http from "node:http";

import { createApp } from "../server.js";

let mockWorker;
let server;
let baseUrl;
let workerUrl;
let modelVersion = "1";

const REFRESH_TOKEN = "test-secret-123";

// Start a server on an available port.
function listen(server) {
    return new Promise((resolve, reject) => {
        server.once("error", reject);

        server.listen(0, "127.0.0.1", () => {
            resolve(
                `http://127.0.0.1:${server.address().port}`
            );
        });
    });
}

// Stop a server.
function close(server) {
    return new Promise((resolve) => {
        server.close(resolve);
    });
}

// Helper for sending JSON requests.
function post(endpoint, payload, headers = {}) {
    return fetch(`${baseUrl}${endpoint}`, {
        method: "POST",
        headers: {
            "Content-Type": "application/json",
            ...headers,
        },
        body: JSON.stringify(payload),
    });
}

// Create an isolated mock FastAPI service.
before(async () => {
    mockWorker = http.createServer(async (req, res) => {
        res.setHeader("Content-Type", "application/json");

        function send(status, body) {
            res.writeHead(status);
            res.end(JSON.stringify(body));
        }

        const info = {
            model_name: "sentimeter-model",
            model_alias: "champion",
            model_version: modelVersion,
        };

        if (req.url === "/ready" && req.method === "GET") {
            return send(200, {
                status: "ready",
                model_version: modelVersion,
            });
        }

        if (
            req.url === "/model-info" &&
            req.method === "GET"
        ) {
            return send(200, {
                ready: true,
                ...info,
            });
        }

        if (
            req.url === "/predict" &&
            req.method === "POST"
        ) {
            let rawBody = "";

            for await (const chunk of req) {
                rawBody += chunk;
            }

            const { text } = JSON.parse(rawBody);

            const sentiment = text.toLowerCase().includes("terrible")
                ? "negative"
                : "positive";

            return send(200, {
                sentiment,
                confidence: 0.94,
                ...info,
            });
        }

        if (
            req.url === "/refresh" &&
            req.method === "POST"
        ) {
            modelVersion = "2";

            return send(200, {
                status: "refreshed",
                model_name: "sentimeter-model",
                model_alias: "champion",
                model_version: modelVersion,
            });
        }

        return send(404, {
            detail: "Not found",
        });
    });

    workerUrl = await listen(mockWorker);

    const app = createApp({
        inferenceUrl: workerUrl,
        refreshToken: REFRESH_TOKEN,
    });

    server = http.createServer(app);
    baseUrl = await listen(server);
});

// Clean up after all tests.
after(async () => {
    await close(server);
    await close(mockWorker);
});

// TEST 1: Health endpoint
test("Health endpoint returns HTTP 200", async () => {
    const response = await fetch(`${baseUrl}/api/health`);

    assert.equal(response.status, 200);

    const body = await response.json();

    assert.equal(body.status, "ok");
    assert.equal(body.service, "sentimeter");
});

// TEST 2: Readiness and model information
test("Readiness and model information are forwarded", async () => {
    const ready = await fetch(`${baseUrl}/api/ready`);

    assert.equal(ready.status, 200);
    assert.equal((await ready.json()).status, "ready");

    const response = await fetch(
        `${baseUrl}/api/model-info`
    );

    assert.equal(response.status, 200);

    const body = await response.json();

    assert.equal(body.ready, true);
    assert.equal(body.model_version, modelVersion);
    assert.equal(body.model_alias, "champion");
});

// TEST 3: Valid predictions
test("Valid predictions are forwarded correctly", async () => {
    const samples = [
        ["Amazing movie!", "positive"],
        ["Terrible movie!", "negative"],
        ["   Great film!   ", "positive"],
        ["a".repeat(10000), "positive"],
    ];

    for (const [text, expected] of samples) {
        const response = await post("/api/predict", {
            text,
        });

        assert.equal(response.status, 200);

        const body = await response.json();

        assert.equal(body.sentiment, expected);
        assert.equal(body.model_version, modelVersion);
        assert.equal(body.model_alias, "champion");
        assert.ok(body.confidence >= 0);
        assert.ok(body.confidence <= 1);
    }
});

// TEST 4: Invalid inputs
test("Invalid prediction inputs return HTTP 400", async () => {
    const payloads = [
        {},
        { text: "" },
        { text: "   \n\t " },
        { text: 12345 },
        { text: null },
        { text: ["great movie"] },
        { text: "a".repeat(10001) },
    ];

    for (const payload of payloads) {
        const response = await post(
            "/api/predict", payload
        );

        assert.equal(response.status, 400);

        const body = await response.json();

        assert.ok(body.detail);
    }
});

// TEST 5: Malformed JSON
test("Malformed JSON returns HTTP 400", async () => {
    const response = await fetch(
        `${baseUrl}/api/predict`,
        {
            method: "POST",
            headers: {
                "Content-Type": "application/json",
            },
            body: '{"text":',
        }
    );

    assert.equal(response.status, 400);
});

// TEST 6: Unauthorized refresh
test("Refresh rejects missing or incorrect tokens", async () => {
    const missing = await post("/api/refresh", {});

    assert.equal(missing.status, 401);

    const incorrect = await post(
        "/api/refresh",
        {},
        { "x-refresh-token": "wrong-token" }
    );

    assert.equal(incorrect.status, 401);
});

// TEST 7: Authorized refresh
test("Authorized refresh updates the model version", async () => {
    const response = await post(
        "/api/refresh",
        {},
        { "x-refresh-token": REFRESH_TOKEN }
    );

    assert.equal(response.status, 200);

    const body = await response.json();

    assert.equal(body.status, "refreshed");
    assert.equal(body.model_version, "2");

    const prediction = await post("/api/predict", {
        text: "Amazing movie!",
    });

    assert.equal(prediction.status, 200);
    assert.equal(
        (await prediction.json()).model_version,
        "2"
    );
});

// TEST 8: Unavailable inference worker
test("Unavailable inference worker returns HTTP 503", async () => {
    const offlineWorker = http.createServer();
    const offlineUrl = await listen(offlineWorker);

    await close(offlineWorker);

    const offlineApp = createApp({
        inferenceUrl: offlineUrl,
    });

    const offlineServer = http.createServer(offlineApp);
    const offlineBase = await listen(offlineServer);

    try {
        const response = await fetch(
            `${offlineBase}/api/ready`
        );

        assert.equal(response.status, 503);
    } finally {
        await close(offlineServer);
    }
});

// TEST 9: Unknown endpoint
test("Unknown API endpoint returns HTTP 404", async () => {
    const response = await fetch(
        `${baseUrl}/api/unknown`
    );

    assert.equal(response.status, 404);
});

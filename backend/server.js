
import express from "express";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const MAX_TEXT_LEN = 10_000;

export function createApp({
    inferenceUrl = process.env.INFERENCE_URL || "http://127.0.0.1:8000",
    refreshToken = process.env.REFRESH_TOKEN || "",
    distDir = path.resolve(__dirname, "../frontend/dist"),
} = {}) {
    const app = express();

    app.use(express.json({ limit: "64kb" }));

    // Forward requests to the Python inference service.
    async function forward(res, endpoint, options = {}) {
        try {
            const response = await fetch(
                `${inferenceUrl}${endpoint}`,
                {
                    ...options,
                    signal: AbortSignal.timeout(60000),
                }
            );

            const body = await response.json();

            return res.status(response.status).json(body);
        } catch {
            return res.status(503).json({
                detail: "Inference worker unavailable.",
            });
        }
    }

    // Check if the Express server is running.
    app.get("/api/health", (_req, res) => {
        res.json({
            status: "ok",
            service: "sentimeter",
        });
    });

    // Check if the approved model is loaded.
    app.get("/api/ready", (_req, res) => {
        return forward(res, "/ready");
    });

    // Retrieve model information.
    app.get("/api/model-info", (_req, res) => {
        return forward(res, "/model-info");
    });

    // Validate input and request a prediction.
    app.post("/api/predict", (req, res) => {
        const { text } = req.body || {};

        if (
            typeof text !== "string" ||
            text.trim().length === 0
        ) {
            return res.status(400).json({
                detail: "Field 'text' must be a non-empty string.",
            });
        }

        if (text.length > MAX_TEXT_LEN) {
            return res.status(400).json({
                detail: `Review exceeds maximum length (${MAX_TEXT_LEN} chars).`,
            });
        }

        return forward(res, "/predict", {
            method: "POST",
            headers: {
                "Content-Type": "application/json",
            },
            body: JSON.stringify({ text }),
        });
    });

    // Protected model refresh endpoint.
    app.post("/api/refresh", (req, res) => {
        if (
            !refreshToken ||
            req.header("x-refresh-token") !== refreshToken
        ) {
            return res.status(401).json({
                detail: "Unauthorized refresh request.",
            });
        }

        return forward(res, "/refresh", {
            method: "POST",
        });
    });

    // Return JSON errors for unknown API endpoints.
    app.use("/api", (_req, res) => {
        res.status(404).json({
            detail: "API endpoint not found.",
        });
    });

    // Serve the built React frontend.
    app.use(express.static(distDir));

    app.get("*", (_req, res) => {
        res.sendFile(
            path.join(distDir, "index.html"),
            (err) => {
                if (err && !res.headersSent) {
                    res.status(404).json({
                        detail: "Frontend build not found.",
                    });
                }
            }
        );
    });

    // Handle malformed JSON and oversized request bodies.
    app.use((err, _req, res, next) => {
        if (res.headersSent) {
            return next(err);
        }

        if (err.type === "entity.parse.failed") {
            return res.status(400).json({
                detail: "Invalid JSON body.",
            });
        }

        if (err.type === "entity.too.large") {
            return res.status(413).json({
                detail: "Request body too large.",
            });
        }

        return res.status(500).json({
            detail: "Internal server error.",
        });
    });

    return app;
}

// Start the server only when executed directly.
if (
    process.argv[1] &&
    path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)
) {
    const port = Number(process.env.PORT || 3000);

    createApp().listen(port, "0.0.0.0", () => {
        console.log(
            `Sentimeter server listening on port ${port}`
        );
    });
}

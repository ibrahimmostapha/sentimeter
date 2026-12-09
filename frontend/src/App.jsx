
import { useEffect, useState } from "react";

const MAX_LENGTH = 10000;

const SAMPLES = [
    {
        label: "Positive review",
        text: "An absolute masterpiece! The cinematography and acting kept me hooked from start to finish.",
    },
    {
        label: "Negative review",
        text: "Boring, predictable plot with terrible acting. I regretted wasting two hours on this film.",
    },
    {
        label: "Mixed review",
        text: "Slow first half, but the emotional ending and strong performances made it well worth watching.",
    },
];

export default function App() {
    const [text, setText] = useState("");
    const [result, setResult] = useState(null);
    const [modelInfo, setModelInfo] = useState(null);
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState("");

    // Retrieve the currently loaded champion model.
    async function fetchModelInfo() {
        try {
            const response = await fetch("/api/model-info");

            if (!response.ok) {
                throw new Error("Model unavailable");
            }

            const data = await response.json();
            setModelInfo(data);
        } catch {
            setModelInfo(null);
        }
    }

    // Check model availability periodically.
    useEffect(() => {
        fetchModelInfo();

        const interval = setInterval(fetchModelInfo, 15000);

        return () => clearInterval(interval);
    }, []);

    function updateText(value) {
        setText(value);
        setResult(null);
        setError("");
    }

    function clearReview() {
        updateText("");
    }

    // Send the review to the Express API.
    async function analyzeSentiment(event) {
        event.preventDefault();

        if (!text.trim()) {
            setError("Please enter a movie review.");
            return;
        }

        if (text.length > MAX_LENGTH) {
            setError("The review exceeds 10,000 characters.");
            return;
        }

        setLoading(true);
        setError("");
        setResult(null);

        try {
            const response = await fetch("/api/predict", {
                method: "POST",
                headers: {
                    "Content-Type": "application/json",
                },
                body: JSON.stringify({
                    text: text.trim(),
                }),
            });

            const data = await response.json();

            if (!response.ok) {
                throw new Error(
                    typeof data.detail === "string"
                        ? data.detail
                        : "Unable to analyze the review."
                );
            }

            setResult(data);
            await fetchModelInfo();
        } catch (err) {
            setError(
                err.message || "Unable to connect to the server."
            );
        } finally {
            setLoading(false);
        }
    }

    const confidence = result
        ? (result.confidence * 100).toFixed(1)
        : 0;

    return (
        <div className="app">
            <header className="header">
                <div className="header-content">
                    <div className="brand">
                        <div className="logo">S</div>

                        <div>
                            <h1>Sentimeter</h1>
                            <p>Intelligent sentiment analysis</p>
                        </div>
                    </div>

                    <div
                        className={`status ${
                            modelInfo?.ready ? "online" : "offline"
                        }`}
                    >
                        <span className="status-dot" />

                        {modelInfo?.ready
                            ? `Model v${modelInfo.model_version} ready`
                            : "Model unavailable"}
                    </div>
                </div>
            </header>

            <main className="container">
                <section className="hero">
                    <span className="eyebrow">
                        MACHINE LEARNING IN PRODUCTION
                    </span>

                    <h2>
                        Understand the sentiment
                        <br />
                        <span>behind every review.</span>
                    </h2>

                    <p>
                        Enter a movie review and let our machine learning
                        model determine whether it expresses positive or
                        negative sentiment.
                    </p>
                </section>

                <div className="workspace">
                    <section className="panel input-panel">
                        <h3>Analyze a review</h3>

                        <p className="muted">
                            Write your own review or choose a sample below.
                        </p>

                        <div className="samples">
                            {SAMPLES.map((sample) => (
                                <button
                                    key={sample.label}
                                    type="button"
                                    className="sample-button"
                                    disabled={loading}
                                    onClick={() => updateText(sample.text)}
                                >
                                    {sample.label}
                                </button>
                            ))}
                        </div>

                        <form onSubmit={analyzeSentiment}>
                            <label htmlFor="review">
                                Movie review
                            </label>

                            <textarea
                                id="review"
                                placeholder="What did you think of the movie?"
                                value={text}
                                maxLength={MAX_LENGTH}
                                disabled={loading}
                                onChange={(event) =>
                                    updateText(event.target.value)
                                }
                            />

                            <div className="textarea-footer">
                                <span>
                                    {text.length.toLocaleString()} /
                                    10,000 characters
                                </span>

                                <button
                                    type="button"
                                    className="clear-button"
                                    onClick={clearReview}
                                    disabled={loading}
                                >
                                    Clear
                                </button>
                            </div>

                            <button
                                className="analyze-button"
                                type="submit"
                                disabled={loading || !text.trim()}
                            >
                                {loading
                                    ? "Analyzing sentiment..."
                                    : "Analyze Sentiment"}
                            </button>
                        </form>

                        {error && (
                            <div className="error" role="alert">
                                {error}
                            </div>
                        )}
                    </section>

                    <section
                        className="panel result-panel"
                        aria-live="polite"
                    >
                        <h3>Analysis result</h3>

                        <p className="muted">
                            Prediction and model confidence.
                        </p>

                        {loading ? (
                            <div className="empty-result">
                                <div className="spinner" />
                                <p>Analyzing your review...</p>
                            </div>
                        ) : result ? (
                            <div className={`result ${result.sentiment}`}>
                                <div className="sentiment-icon">
                                    {result.sentiment === "positive"
                                        ? "+"
                                        : "−"}
                                </div>

                                <h2 className="sentiment-label">
                                    {result.sentiment}
                                </h2>

                                <p className="muted">
                                    Predicted sentiment
                                </p>

                                <div className="confidence-heading">
                                    <span>Model confidence</span>
                                    <strong>{confidence}%</strong>
                                </div>

                                <div
                                    className="confidence-bar"
                                    role="progressbar"
                                    aria-label="Model confidence"
                                    aria-valuenow={Number(confidence)}
                                    aria-valuemin={0}
                                    aria-valuemax={100}
                                >
                                    <div
                                        className="confidence-fill"
                                        style={{
                                            width: `${confidence}%`,
                                        }}
                                    />
                                </div>

                                <div className="prediction-meta">
                                    <div>
                                        <span>Model version</span>
                                        <strong>
                                            v{result.model_version}
                                        </strong>
                                    </div>

                                    <div>
                                        <span>Model alias</span>
                                        <strong>
                                            {result.model_alias}
                                        </strong>
                                    </div>
                                </div>
                            </div>
                        ) : (
                            <div className="empty-result">
                                <div className="empty-icon">◎</div>

                                <h4>No analysis yet</h4>

                                <p>
                                    Submit a movie review to see its
                                    predicted sentiment here.
                                </p>
                            </div>
                        )}
                    </section>
                </div>

                <section className="panel model-panel">
                    <div className="model-header">
                        <div>
                            <span className="eyebrow">
                                PRODUCTION MODEL
                            </span>

                            <h3>Model information</h3>
                        </div>

                        <button
                            className="sample-button"
                            onClick={fetchModelInfo}
                        >
                            Check status
                        </button>
                    </div>

                    <div className="model-grid">
                        <div className="model-item">
                            <span>Model name</span>
                            <strong>
                                {modelInfo?.model_name || "Unavailable"}
                            </strong>
                        </div>

                        <div className="model-item">
                            <span>Loaded version</span>
                            <strong>
                                {modelInfo?.model_version
                                    ? `v${modelInfo.model_version}`
                                    : "—"}
                            </strong>
                        </div>

                        <div className="model-item">
                            <span>Registry alias</span>
                            <strong>
                                {modelInfo?.model_alias || "—"}
                            </strong>
                        </div>

                        <div className="model-item">
                            <span>Algorithm</span>
                            <strong>Logistic Regression</strong>
                        </div>
                    </div>
                </section>
            </main>

            <footer>
                <strong>Sentimeter</strong>
                <span>MLOps Final Project · AIDE 505</span>
                <span>React · Express · FastAPI · MLflow</span>
            </footer>
        </div>
    );
}

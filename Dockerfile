
# Stage 1: Build React frontend
FROM node:20-bookworm-slim AS frontend-builder

WORKDIR /build/frontend

COPY frontend/package*.json ./
RUN npm ci

COPY frontend/ ./
RUN npm run build


# Stage 2: Production runtime
FROM node:20-bookworm-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=3000 \
    INFERENCE_URL=http://127.0.0.1:8000 \
    MODEL_NAME=sentimeter-model \
    MODEL_ALIAS=champion

WORKDIR /app

# Install Python and required system tools
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-venv curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python inference dependencies
COPY ml_service/requirements.txt /app/ml_service/requirements.txt

RUN python3 -m venv /opt/venv && \
    /opt/venv/bin/pip install --no-cache-dir --upgrade pip && \
    /opt/venv/bin/pip install --no-cache-dir \
    -r /app/ml_service/requirements.txt

# Install Node.js production dependencies
COPY backend/package*.json /app/backend/
RUN cd /app/backend && npm ci --omit=dev

# Copy application source files
COPY ml_service/ /app/ml_service/
COPY backend/server.js /app/backend/server.js

# Copy built React files from Stage 1
COPY --from=frontend-builder /build/frontend/dist /app/frontend/dist

# Copy and prepare startup script
COPY start.sh /app/start.sh
RUN sed -i 's/\r$//' /app/start.sh && chmod +x /app/start.sh

EXPOSE 3000

CMD ["/app/start.sh"]

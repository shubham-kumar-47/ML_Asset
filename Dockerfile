# Stage 1: Build
FROM python:3.11-slim as builder
WORKDIR /app
COPY pyproject.toml requirements.txt ./
COPY ml_asset/ ./ml_asset/
RUN pip install --no-cache-dir build && python -m build --wheel

# Stage 2: Runtime
FROM python:3.11-slim
WORKDIR /app
COPY --from=builder /app/dist/*.whl /tmp/
RUN pip install --no-cache-dir /tmp/*.whl[all] && rm /tmp/*.whl
COPY templates/ ./templates/
ENV ML_ASSET_OUTPUT_DIR=/app/results
ENV ML_ASSET_LOG_LEVEL=INFO
EXPOSE 8080
ENTRYPOINT ["ml-asset-mcp"]
CMD ["--host", "0.0.0.0", "--port", "8080"]

#!/usr/bin/env bash
# Start Jaeger all-in-one (UI + OTLP). Use with run_dev.sh and TRACING_ENABLED=true, OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318
set -e
docker run -d --name jaeger \
  -p 16686:16686 \
  -p 4318:4318 \
  -e COLLECTOR_OTLP_ENABLED=true \
  jaegertracing/all-in-one:latest
echo "Jaeger started. UI: http://localhost:16686  OTLP HTTP: http://localhost:4318"
echo "Stop with: docker stop jaeger && docker rm jaeger"

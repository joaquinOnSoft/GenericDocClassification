@echo off
setlocal

cls

set "COMPOSE_FILE=docker-compose.yaml;docker-compose.windows.yaml"

docker compose down -v --remove-orphans
docker compose build --no-cache
docker compose up -d

endlocal
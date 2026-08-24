.PHONY: dev graph web clean help

SHELL=/bin/bash

## Start LangGraph Agent Server and Web UI together
dev:
	@langgraph dev --no-browser --no-reload --port 2024 & graph_pid=$$!; \
	uvicorn web_app.app.main:app --reload --host 0.0.0.0 --port 8000 & web_pid=$$!; \
	trap 'kill $$graph_pid $$web_pid 2>/dev/null || true' INT TERM EXIT; \
	wait

## Start only the LangGraph Agent Server
graph:
	langgraph dev --no-browser --no-reload --port 2024

## Start only the Web UI (requires the Agent Server)
web:
	uvicorn web_app.app.main:app --reload --host 0.0.0.0 --port 8000

## Remove Python cache files
clean:
	find . -name "__pycache__" -type d -exec rm -r {} \+

## Display help information
help:
	@echo "Available commands:"
	@echo "  make dev           - Start Agent Server and Web UI"
	@echo "  make graph         - Start only LangGraph Agent Server"
	@echo "  make web           - Start only Web UI"
	@echo "  make clean         - Remove Python cache files"
	@echo "  make help          - Display this help information"

# Default target
.DEFAULT_GOAL := help

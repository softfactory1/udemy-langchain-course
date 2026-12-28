.DEFAULT_GOAL := help
.PHONY: mcp-list-schemas mcp-run-inspector mcp-docs-server

# Colors for terminal output
BLUE := \033[36m
BOLD := \033[1m
RESET := \033[0m

##@ Getting Started
help: ## Show this help message
	@echo ""
	@echo "$(BOLD)Udemy Langchain course$(RESET)"
	@echo "Usage: make [target]"
	@echo ""
	@awk 'BEGIN {FS = ":.*##"; printf ""} \
		/^[a-zA-Z0-9_-]+:.*?##/ { printf "  $(BLUE)%-22s$(RESET) %s\n", $$1, $$2 } \
		/^##@/ { printf "\n$(BOLD)%s$(RESET)\n", substr($$0, 5) }' $(MAKEFILE_LIST)
	@echo ""


mcp-list-schemas:
	uv run fastmcp list docs.py --input-schema


mcp-run-inspector:
	uv run fastmcp dev inspector docs.py

mcp-docs-server:
	uv run fastmcp run docs.py --transport http --port 8086 --host 127.0.0.1

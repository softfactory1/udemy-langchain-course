.DEFAULT_GOAL := help
.PHONY: install-deepagents-code install-remotion-skills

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


install-deepagents-code:
	uv tool install --python 3.14 "deepagents-code[ollama]"

install-remotion-skills:
	# global for all projects
	# npx skills add vercel-labs/skills --skill find-skills --agent deepagents -g
	npx skills add vercel-labs/skills --skill find-skills --agent deepagents
	npx skills add remotion-dev/skills --bypass-audit

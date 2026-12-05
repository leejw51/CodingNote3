.DEFAULT_GOAL := help
.PHONY: help run cli envelope test format build clean

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  make %-8s %s\n", $$1, $$2}'

run: ## Serve the web UI (WASM) at http://127.0.0.1:8080
	trunk serve --release --open

cli: ## Run the native CLI (MSG="hello" skips the prompt, SHOW=1 reveals the mnemonic)
	cargo run --release --example cli -- $(if $(SHOW),--show-mnemonic) $(if $(MSG),"$(MSG)")

envelope: ## Run the hybrid envelope demo (MSG="text" seals your text instead of a random key)
	cargo run --release --example envelope $(if $(MSG),-- "$(MSG)")

test: ## Run the unit tests
	cargo test --release

format: ## Format the Rust code
	cargo fmt

build: ## Build the static web site into dist/
	trunk build --release

clean: ## Remove build output
	cargo clean
	rm -rf dist

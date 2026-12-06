live_commands := live-home live-start live-stop live-status
.PHONY: build dry-run live down status test $(live_commands)

build dry-run live down status $(live_commands):
	@./scripts/kata $@

test:
	@./scripts/test

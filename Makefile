.PHONY: build dry-run live down status test

build dry-run live down status:
	@./scripts/kata $@

test:
	@./scripts/test

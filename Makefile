live_commands := live-home live-start live-stop live-status
.PHONY: build dry-run live stop down status test $(live_commands)

build dry-run live stop down status $(live_commands):
	@./scripts/kata $@

test:
	@./scripts/test

TARGET ?= kettle
MASK ?= rgb
DX ?= 0
DY ?= 0
STEPS ?= 60
.PHONY: mujoco
mujoco:
	@mkdir -p runs/mujoco
	@docker compose -f compose.mujoco.yaml build sim
	@KATA_UID="$$(id -u)" KATA_GID="$$(id -g)" docker compose -f compose.mujoco.yaml run --rm --no-deps sim --target "$(TARGET)" --mask "$(MASK)" --dx "$(DX)" --dy "$(DY)" --steps "$(STEPS)"

SIM_PORT ?= 19071
.PHONY: mujoco-view
mujoco-view:
	@docker compose -f compose.mujoco.yaml build sim
	@bind_ip=$$(tailscale ip -4) && test -n "$$bind_ip" && python3 -m simulation.preview --bind "$$bind_ip" --port "$(SIM_PORT)"

# Ingestion pipeline, end to end. Each stage gates the next: a failing stage
# returns a non-zero exit code and make stops, which is the whole point of
# having gates rather than warnings.

PY := uv run python
COUNT ?= 15000
ESCI_PRODUCTS ?= 50000
SEED ?= 42
FAIL_UNDER ?= 0.85

.PHONY: pipeline generate esci mix eval bench validate embed publish probe ground-truth retrieval proto-tools proto proto-check test test-slow serve go-test clean help

help:
	@grep -E '^[a-z-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

pipeline: generate esci mix validate embed publish probe ground-truth ## Run every stage, raw data to a published bundle

generate: ## Synthesise raw ads with seeded defects
	$(PY) scripts/generate_raw_ads.py --count $(COUNT) --seed $(SEED) --out data/raw/ads_generated.jsonl

esci: data/raw/ads_esci.jsonl ## Import real products and labelled queries from ESCI (1.2GB download, deleted after)

# A file target, so re-running the pipeline doesn't download it all again.
data/raw/ads_esci.jsonl:
	uv run --extra data python scripts/import_esci.py --products $(ESCI_PRODUCTS) --seed $(SEED) --out $@

mix: ## Interleave generated and ESCI ads into data/raw/ads_raw.jsonl
	$(PY) scripts/mix_raw_ads.py --seed $(SEED)

validate: ## Phase 1: clean + reject, gated on pass rate
	$(PY) -m ingestion.validate --fail-under $(FAIL_UNDER)
	$(PY) scripts/check_oracle.py

embed: ## Phase 2: generate embeddings, gated on the token limit
	$(PY) -m ingestion.embed

publish: ## Phase 2: verify and swap a versioned bundle into place
	$(PY) -m ingestion.publish

probe: ## Sanity-check the published vectors with brute-force search
	$(PY) scripts/probe_embeddings.py

ground-truth: ## Exact top-10 + query vectors, the ground truth for HNSW recall
	$(PY) scripts/probe_embeddings.py --k 10 --dump-ground-truth data/eval/ground_truth.json

eval: ## Relevance against ESCI's labels, and the similarity cutoff sweep
	$(PY) scripts/eval_relevance.py

bench: ## HNSW recall, latency, throughput and memory
	uv run --extra serve python scripts/bench_retrieval.py

PORT ?= 50051

retrieval: ## Serve retrieval over gRPC for the latest bundle
	$(PY) -m retrieval --root data/published --port $(PORT)

PROTOC := $(PY) -m grpc_tools.protoc -I proto
PROTOS := proto/adretrieval/v1/retrieval.proto

# Go code generators, pinned to the same versions as the runtime libraries in
# serving/go.mod and installed into serving/bin (gitignored), so everyone
# generates byte-identical code.
GO_MODULE := github.com/Shofiya2003/ad-retrieval-ranking/serving
GO_TOOLS := $(CURDIR)/serving/bin
PROTOC_GEN_GO := google.golang.org/protobuf/cmd/protoc-gen-go@v1.36.12
PROTOC_GEN_GO_GRPC := google.golang.org/grpc/cmd/protoc-gen-go-grpc@v1.6.2
GO_PLUGINS := --plugin=protoc-gen-go=$(GO_TOOLS)/protoc-gen-go --plugin=protoc-gen-go-grpc=$(GO_TOOLS)/protoc-gen-go-grpc
go_out = --go_out=$(1) --go_opt=module=$(GO_MODULE) --go-grpc_out=$(1) --go-grpc_opt=module=$(GO_MODULE)
py_out = --python_out=$(1) --grpc_python_out=$(1) --pyi_out=$(1)

proto-tools: ## Install the pinned Go protoc plugins into serving/bin
	GOBIN=$(GO_TOOLS) go install $(PROTOC_GEN_GO)
	GOBIN=$(GO_TOOLS) go install $(PROTOC_GEN_GO_GRPC)

proto: proto-tools ## Regenerate the Python and Go gRPC code from the .proto
	$(PROTOC) $(call py_out,.) $(PROTOS)
	$(PROTOC) $(GO_PLUGINS) $(call go_out,serving) $(PROTOS)

proto-check: proto-tools ## Fail if the committed generated code is out of date
	@tmp=$$(mktemp -d) && mkdir -p $$tmp/py $$tmp/go \
		&& $(PROTOC) $(call py_out,$$tmp/py) $(PROTOS) \
		&& $(PROTOC) $(GO_PLUGINS) $(call go_out,$$tmp/go) $(PROTOS) \
		&& for f in $$(cd $$tmp/py && find . -name '*.py*'); do cmp -s $$tmp/py/$$f $$f || { echo "stale: $$f (run make proto)"; exit 1; }; done \
		&& for f in $$(cd $$tmp/go && find . -name '*.go'); do cmp -s $$tmp/go/$$f serving/$$f || { echo "stale: serving/$$f (run make proto)"; exit 1; }; done \
		&& echo "generated code is up to date"

test: ## Fast suite (no model download)
	uv run pytest

test-slow: ## Tests that load the real model
	uv run pytest -m slow

serve: ## Run the Go HTTP serving layer (CONFIG=... for a config file, FAKE=1 without replicas)
	cd serving && go run ./cmd/server $(if $(CONFIG),-config $(abspath $(CONFIG))) $(if $(FAKE),-fake)

go-test: ## Go vet + unit tests, with the race detector
	cd serving && go vet ./... && go test -race ./...

clean: ## Delete all generated data
	rm -rf data/raw/* data/clean/* data/embedded data/published data/eval

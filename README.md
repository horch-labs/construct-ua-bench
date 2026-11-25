## prozoro-ner-bench


### setup

The Prozorro API docs ([ProzorroUKR/openprocurement.api](https://github.com/ProzorroUKR/openprocurement.api)) are included as a git submodule in `.context/openprocurement.api`, so agents have the API docs on hand as context.

Clone with the submodule:

```bash
git clone --recurse-submodules <this-repo-url>
```

Already cloned without it? Run:

```bash
git submodule update --init --recursive
```

To pull the latest upstream docs:

```bash
git submodule update --remote .context/openprocurement.api
```

### structure

```
.
├── .context/openprocurement.api/   # submodule: Prozorro API source + docs (docs/source/)
├── docs/
│   ├── doc_schema.json             # JSON Schema of GET /api/2.5/contracts/{id} -> data
│   └── examples/
│       └── <contractID>/           # e.g. UA-2026-11-25-019445-a-a1
│           ├── contract.json       # full API response
│           └── documents/          # attached files under their original titles (pdf, odt, ppt, p7s, ...)
├── src/                            # python package (uv project)
├── pyproject.toml
├── uv.lock
└── AGENT.md                        # notes for coding agents
```

Python env: `uv sync`

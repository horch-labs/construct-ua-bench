## prozoro-ner-bench

As of November 2026, the public Prozorro contracts feed holds **29,163,810 signed contracts** (status `active` or `terminated`) out of **29,773,343 unique contracts** (counted with `src/count.py`).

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

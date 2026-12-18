## ConStruct-UA

**Structured Extraction from Ukrainian Procurement Contracts**

As of November 2026, the public Prozorro contracts feed holds **29,163,810 signed contracts** (status `active` or `terminated`) out of **29,773,343 unique contracts** (counted with `src/count.py`).

## colab/gdrive 

* [prozoro-ner-bench](https://colab.research.google.com/drive/1d8tCGmi42pDTbWGZjZV1HJ-BEKf1CDsC)
* [prozoro-ner-bench-hfilter](https://colab.research.google.com/drive/17dK2Zy4EtvHE1n-5Mn4Cpijns5KlQw_u)
* [docs](https://drive.google.com/drive/u/0/folders/1cSngWm0fpKSDo6d4rfWjWeZsNFSbV56a)
* [the bench itself](https://drive.google.com/drive/u/0/folders/13lPpHatOFHesjns2aR-5LlCqpaV479rg) 
* [the paper draft](https://docs.google.com/document/d/1YoeNscg78JqXTLP8reZpYJTNRlrn0ywN5brEdlyVeMI/edit?usp=sharing) 
* [gemma-4-12b-it benchmarking notebook](https://colab.research.google.com/drive/1bnD1RK23WMXdSlVYUXaK7f2NCpceZtVO)
* [gemma-4-12b-it SFT notebook](...)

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

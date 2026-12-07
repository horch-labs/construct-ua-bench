"""Project-wide constants shared between modules. Paths are anchored at the repo root,
so scripts work from any cwd. Module-specific tuning stays in its own module."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# datasets
BENCH_DIR = ROOT / "bench"  # the bench, mirrored from Google Drive by src.download
DATA_DIR = ROOT / "data"  # raw sample written by src.fetch

# resources
FULL_SCHEMA_PATH = ROOT / "src" / "schemas" / "full_schema.json"
DET_SCHEMA_PATH = ROOT / "src" / "schemas" / "det_schema.json"
ABBREVIATIONS_PATH = ROOT / "src" / "abbreviations.txt"

# state
COUNT_STATE_DIR = ROOT / ".cache" / "count"
BENCH_DB_PATH = ROOT / "results" / "bench.sqlite"  # bench results, one row per contract per run

# Google Drive (src.download); both files are gitignored
GDRIVE_CLIENT_SECRET_PATH = ROOT / "client_secret.json"
GDRIVE_TOKEN_PATH = ROOT / "token.json"
GDRIVE_BENCH_FOLDER_ID = "13lPpHatOFHesjns2aR-5LlCqpaV479rg"  # "the bench itself" (README)

# Prozorro API
PROZORRO_API = "https://public-api.prozorro.gov.ua/api/2.5"
SIGNED_STATUSES = {"active", "terminated"}

# detached digital signatures (KEP / CAdES / ASiC): never documents to read
SIGNATURE_EXT = {".p7s", ".p7m", ".sig", ".asice", ".asics", ".pkcs7"}

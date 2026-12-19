"""Upload the DocuMind dataset to Kaggle (requires ~/.kaggle/kaggle.json or KAGGLE_USERNAME/KAGGLE_KEY)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kaggle.api.kaggle_api_extended import KaggleApi

DATASET_DIR = Path("kaggle_dataset")
SLUG = "documind-ai-documents"


def main() -> None:
    api = KaggleApi()
    api.authenticate()
    # create dataset if needed then upload new version
    try:
        api.dataset_create_new(DATASET_DIR, dir_mode="zip", convert_to_csv=False,
                               public=True, quiet=False)
    except Exception as e:
        print(f"create_new failed ({e}); trying version upload")
        api.dataset_create_version(str(DATASET_DIR), version_notes="DocuMind AI v1",
                                   dir_mode="zip", quiet=False)
    print(f"https://www.kaggle.com/datasets/{api.get_config_value('username')}/{SLUG}")


if __name__ == "__main__":
    main()

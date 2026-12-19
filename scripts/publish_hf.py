"""Upload the fine-tuned adapter + model card to Hugging Face."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from huggingface_hub import HfApi

REPO_ID = "kjkhkj/documind-ai-extractor"
LOCAL = Path("artifacts/adapters/documind-lora")


def main() -> None:
    api = HfApi()
    api.create_repo(REPO_ID, repo_type="model", exist_ok=True, private=False)
    # upload adapter weights + configs + tokenizer
    api.upload_folder(folder_path=str(LOCAL), repo_id=REPO_ID,
                      path_in_repo="", ignore_patterns=["*_ckpt/*", "optimizer*"])
    # model card
    card = Path("MODEL_CARD.md").read_text(encoding="utf-8")
    api.upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md",
                    repo_id=REPO_ID)
    print(f"https://huggingface.co/{REPO_ID}")


if __name__ == "__main__":
    main()

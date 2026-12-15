import json
import os


def save_checkpoint_metadata(checkpoint_path: str, training_device: str, torch_threads: int) -> None:
    metadata_path = f"{checkpoint_path}.meta.json"
    temporary_path = f"{metadata_path}.tmp"
    with open(temporary_path, "w", encoding="utf-8") as file:
        json.dump({"training_device": training_device, "torch_threads": torch_threads}, file)
    os.replace(temporary_path, metadata_path)


def load_checkpoint_metadata(
    checkpoint_path: str,
    fallback_device: str,
    fallback_threads: int,
) -> dict[str, str | int]:
    metadata_path = f"{checkpoint_path}.meta.json"
    if not os.path.isfile(metadata_path):
        save_checkpoint_metadata(checkpoint_path, fallback_device, fallback_threads)
    with open(metadata_path, encoding="utf-8") as file:
        metadata = json.load(file)
    if not isinstance(metadata.get("training_device"), str) or not isinstance(metadata.get("torch_threads"), int):
        raise ValueError(f"Invalid checkpoint metadata: {metadata_path}")
    return metadata

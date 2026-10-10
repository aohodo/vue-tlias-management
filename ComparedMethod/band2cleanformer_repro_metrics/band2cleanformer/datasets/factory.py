from typing import Any, Dict, Tuple

from torch.utils.data import Dataset

from .npz_dataset import get_npz_artifact_dataset
from .ssed_eog_multich import get_SSED_MultiChannel_dataset as get_SSED_EOG_MultiChannel_dataset
from .SSED_EMGDataset import get_SSED_EMG_dataset


def build_datasets(config: Dict[str, Any]) -> Tuple[Dataset, Dataset, Dataset]:
    """
    Dataset factory for the two dataset files supplied by the user.

    Supported types:
      - ssed_eog_multich / ssed_eog / eog_mat:
          uses SSEDMutiChDataset.py style loader.
          Required config: EEG_path, noise_path.
          Returns TensorDataset(clean, noisy), both [N, 19, 512].

      - ssed_emg_npz / ssed_emg / emg_npz:
          uses SSED_EMGDataset.py style loader.
          Required config: data_path containing train.npz, val.npz, test.npz.
          Returns TensorDataset(clean, noisy), both [N, C, T].

      - npz / custom_npz:
          generic NPZ loader retained for compatibility.
    """
    dataset_cfg = config.get("dataset", config)
    dataset_type = str(dataset_cfg.get("type", "ssed_eog_multich")).lower()

    if dataset_type in ["ssed_eog_multich", "ssed_eog", "eog_mat", "ssed_multichannel", "ssed_mat"]:
        return get_SSED_EOG_MultiChannel_dataset(dataset_cfg)

    if dataset_type in ["ssed_emg_npz", "ssed_emg", "emg_npz", "emg"]:
        return get_SSED_EMG_dataset(dataset_cfg)

    if dataset_type in ["npz", "custom_npz"]:
        return get_npz_artifact_dataset(dataset_cfg)

    raise ValueError(
        f"Unknown dataset.type={dataset_type}. "
        "Use ssed_eog_multich for SSEDMutiChDataset.py or ssed_emg_npz for SSED_EMGDataset.py."
    )

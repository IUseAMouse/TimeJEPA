import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import fev_scores as FS


def test_the_ercot_tasks_are_marked_for_the_published_model_and_not_for_a_trunk(tmp_path):
    rows = pd.DataFrame({"task_name": ["ercot_1H", "m5_1D"], "SQL": [0.5, 0.7]})
    for name in ("timessm-10m_flip", "trunk_4_10k_items"):
        rows.to_csv(tmp_path / f"{name}.csv", index=False)
    marked = lambda spec: FS.load_ours(str(spec)).set_index("task_name")["trained_on_this_dataset"].to_dict()
    assert marked(tmp_path / "timessm-10m_flip.csv") == {"ercot_1H": True, "m5_1D": False}
    assert marked(tmp_path / "trunk_4_10k_items.csv") == {"ercot_1H": False, "m5_1D": False}
    assert marked(f"trunk_whole={tmp_path / 'timessm-10m_flip.csv'}") == {"ercot_1H": False, "m5_1D": False}

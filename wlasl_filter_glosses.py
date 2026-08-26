"""
wlasl_filter_glosses.py -- Step 1 of the WLASL word-model pipeline.

IMPORTANT: this dataset's split files (nslt_100.json, nslt_300.json, etc.)
already ARE the top-N-word selection -- no frequency filtering needed here.
Each entry maps a video_id to {"subset": ..., "action": [class_id,
start_frame, end_frame]}. class_id is a number, so we use
wlasl_class_list.txt (id<TAB>gloss, one per line) to turn it into the
actual word, and also keep start_frame/end_frame so extraction can trim
each clip to just the sign instead of the whole video.

Before running this:
  1. From https://www.kaggle.com/datasets/risangbaskoro/wlasl-processed/data
     download nslt_300.json (or whichever split matches config.WLASL_NUM_CLASSES)
     and wlasl_class_list.txt.
  2. Place them at config.WLASL_SPLIT_JSON_PATH and config.WLASL_CLASS_LIST_PATH.

Run:
    python wlasl_filter_glosses.py
"""

import json
import logging

import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("signbridge.wlasl_filter")


def load_class_list():
    """wlasl_class_list.txt: 'id<TAB>gloss' per line -> {id: gloss}"""
    id_to_gloss = {}
    with open(config.WLASL_CLASS_LIST_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            class_id, gloss = line.split("\t", 1)
            id_to_gloss[int(class_id)] = gloss
    return id_to_gloss


def main():
    try:
        with open(config.WLASL_SPLIT_JSON_PATH, "r", encoding="utf-8") as f:
            split_data = json.load(f)
    except FileNotFoundError:
        logger.error(
            "Could not find %s.\n"
            "Download nslt_300.json (or your chosen split) from "
            "https://www.kaggle.com/datasets/risangbaskoro/wlasl-processed/data "
            "and place it there.",
            config.WLASL_SPLIT_JSON_PATH,
        )
        return

    try:
        id_to_gloss = load_class_list()
    except FileNotFoundError:
        logger.error(
            "Could not find %s.\n"
            "Download wlasl_class_list.txt from the same Kaggle dataset "
            "and place it there.",
            config.WLASL_CLASS_LIST_PATH,
        )
        return

    # selected: {gloss: [{"video_id": ..., "start": ..., "end": ..., "subset": ...}, ...]}
    selected = {}
    unknown_class_ids = set()

    for video_id, info in split_data.items():
        class_id, start_frame, end_frame = info["action"]
        gloss = id_to_gloss.get(class_id)
        if gloss is None:
            unknown_class_ids.add(class_id)
            continue
        selected.setdefault(gloss, []).append({
            "video_id": video_id,
            "start": start_frame,
            "end": end_frame,
            "subset": info.get("subset", "train"),
        })

    with open(config.WLASL_SELECTED_JSON, "w", encoding="utf-8") as f:
        json.dump(selected, f, indent=2)

    counts = [len(v) for v in selected.values()]
    logger.info(
        "Built selection: %d glosses, %d total clips (min %d / avg %.1f / max %d per word)",
        len(selected), sum(counts), min(counts), sum(counts) / len(counts), max(counts),
    )
    if unknown_class_ids:
        logger.warning("%d class IDs had no match in wlasl_class_list.txt: %s",
                        len(unknown_class_ids), sorted(unknown_class_ids))
    logger.info("Saved to %s", config.WLASL_SELECTED_JSON)
    logger.info("Sample glosses: %s", list(selected.keys())[:15])
    logger.info("Next: python wlasl_extract_sequences.py")


if __name__ == "__main__":
    main()
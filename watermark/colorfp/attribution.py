"""Optional attribution across tokenizer/partition groups."""

from .colorfp import ColorFP


class ColorFPAttributor:
    """Use one detector per group, registering only that group's models.

    Model IDs must be globally unique. A detector can use model=None; detection
    needs the tokenizer and partition, but never invokes an LLM.
    """

    def __init__(self, detectors: dict[str, ColorFP]):
        if not detectors:
            raise ValueError("At least one detector group is required")
        self.detectors = dict(detectors)
        seen_models = set()
        for group, detector in self.detectors.items():
            if not isinstance(group, str) or not group or not isinstance(detector, ColorFP):
                raise ValueError("Groups must map nonempty names to ColorFP instances")
            models = set(detector.config.fingerprint_registry)
            if not models:
                raise ValueError("Every attribution group must register at least one model")
            if seen_models & models:
                raise ValueError("Model IDs must be globally unique across groups")
            seen_models.update(models)

    def detect_watermark(self, text: str):
        groups = {name: detector.detect_watermark(text)
                  for name, detector in self.detectors.items()}
        matches = [{"group": name, "model_id": result["attributed_model"],
                    "partition_id": result["partition_id"]}
                   for name, result in groups.items() if result["registry_match"]]
        # No unique attribution when another group cannot yet be ruled out.
        sufficient = all(result["sufficient_evidence"] for result in groups.values())
        if len(matches) > 1:
            status = "ambiguous"
        elif not sufficient:
            status = "insufficient_evidence"
        else:
            status = "matched" if matches else "unattributed"
        return {
            "status": status,
            "attributed_model": matches[0]["model_id"] if status == "matched" else None,
            "matches": matches, "group_results": groups,
        }

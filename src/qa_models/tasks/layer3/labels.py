"""Final six-class diagnosis taxonomy shared by every Layer-3 model."""

DIAGNOSIS_LABELS = (
    "circumstance_error",
    "entity_substitution",
    "numerical_distortion",
    "predicate_error",
    "unsupported_addition",
    "unsupported_reference",
)
LABEL_TO_ID = {label: index for index, label in enumerate(DIAGNOSIS_LABELS)}
ID_TO_LABEL = dict(enumerate(DIAGNOSIS_LABELS))

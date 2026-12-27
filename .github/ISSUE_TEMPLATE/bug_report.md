name: Bug report
description: Report a bug or incorrect diagnostic in Tensor X-Ray
labels: [bug]
body:
  - type: input
    id: version
    attributes:
      label: Tensor X-Ray version
      placeholder: "txray --version"
    validations:
      required: true
  - type: textarea
    id: repro
    attributes:
      label: Minimal reproduction
      description: Command or short Python snippet using synthetic or public pinned checkpoint. Do NOT include authentication tokens, signed URLs, private model IDs, personal filesystem paths, or proprietary weights.
    validations:
      required: true
  - type: textarea
    id: output
    attributes:
      label: Observed output (--json preferred)
    validations:
      required: true
  - type: textarea
    id: expected
    attributes:
      label: Expected behavior
    validations:
      required: true

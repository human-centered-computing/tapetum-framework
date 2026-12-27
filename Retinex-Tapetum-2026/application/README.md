# Application standards

GitHub `standards.json` provides the common defaults. The Colab Start setup downloads and lists them. Users can edit the form, then choose **Tümüne uygula** (Apply to all); this writes `/content/Retinex-Tapetum-2026/application/standards.json` and updates registered panels. Newly opened model panels read that Colab file, accepting only supported keys. Per-model overrides remain independent. The GitHub file is never changed by the Colab form. Starting or applying configuration never starts training or evaluation.

Each field declares its control: `textbox` (scalar), `combobox` (single choice), `checkbox` (boolean), or `checkbox_group` (multiple boolean choices). The metrics map explicitly records true/false for every choice. The Apply operation prints the exact JSON written to the Colab application folder; its field definitions are preserved.


`comparison_standard.json` is the fixed **Code Development Standard**: four semantic comparison stages and applicable nested components, with empty objects for unsupported stages. It is downloaded and SHA-verified by the pinned bootstrap, is not editable in Start or Apply to all, and is separate from session defaults. Comparison maps semantic stages to actual saved output files; no output is invented for unsupported stages.

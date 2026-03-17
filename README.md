# Attribution-Guided Decoding

<p align="center">
  <img src="agd_teaser.png" width="60%" alt="AGD Overview">
</p>


Attribution-Guided Decoding (AGD) is a fine-tuning-free, non-interventionist way to make LLM outputs better match what you actually asked for (e.g., boost instruction following capabilites or improve factuality).

Instead of steering activations, we keep the model intact and change only the decision rule at decoding time. At each generation step, among the next-token candidates the model already considers likely, we pick the one whose prediction is most strongly attributed to a user-defined Region of Interest (ROI) in the input or model internals, measured via attribution (e.g. LRP).

## Installation

Requires packages listed in `requirements.txt`.
Can be installed via e.g. `pip`.

## Usage example

```bash
python -m src.main \
    --model_name meta-llama/Llama-3.1-8B-Instruct \
    --dataset_path iheval/single_aligned.jsonl \
    --generation_methods relevance \
    --explanation_method attnLRP \
    --task_type context
```

## Supported Models

Basically any language model supported by [LXT](https://github.com/rachtibat/LRP-eXplains-Transformers?tab=readme-ov-file#-supported-models).


## Distributed Processing

The tool supports dataset partitioning for parallel evaluation via SLURM array jobs:

```bash
python -m src.main \
    --partition 0 --num_partitions 4 ...
```

Don't specify `--partition` and `--num_partitions` for single-process evaluation.

## Citation

```bibtex
@inproceedings{komorowski2026attributionguided,
  title={Attribution-Guided Decoding},
  author={Piotr Komorowski and Elena Golimblevskaia and Reduan Achtibat and Thomas Wiegand and Sebastian Lapuschkin and Wojciech Samek},
  booktitle={The Fourteenth International Conference on Learning Representations},
  year={2026},
  url={https://openreview.net/forum?id=ifBXz7ABV0}
}
```

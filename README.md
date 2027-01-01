# Fine-tune a vision-language model, one small step at a time

[![CI](https://github.com/alifarzadjamali/practical-vlm-finetuning/actions/workflows/ci.yml/badge.svg)](https://github.com/alifarzadjamali/practical-vlm-finetuning/actions/workflows/ci.yml)

I put these five lessons together around a fashion example. Start by asking Qwen2-VL 2B about one photo, save its answer, then try the same question after training a LoRA adapter on your own labelled images. Keeping that first answer gives you something to compare against.

Start with [the held-out photo](data/samples/images/sample_002.jpg) and ask **“Describe this outfit for a fashion product page.”** The supplied label describes a black leather blazer, a white ribbed crop top and taupe trousers. In a local baseline run, Qwen picked out the black leather blazer, white crop top and high-waisted trousers, then spent several sentences suggesting occasions to wear them. It left out the ribbed texture and taupe colour in the label. When you train an adapter, check whether it picks up those details on a held-out photo and stays closer to the product-page brief.

Lesson 4 asks the base model and your trained adapter the identical question about that photo, then saves the label and both answers in `outputs/comparison.json`. [Evaluation example](data/samples/eval.jsonl) · [Comparison script](lessons/04_compare_models.py)

The two photos let you check the data format and try inference. For a training comparison, bring your own labelled training images and keep the evaluation images separate. The repository publishes the lessons and reference labels. You generate the before-and-after captions locally.

## What you will learn

By the end, you will know how to:

- check whether your machine is ready
- run the base model and capture a baseline
- shape your own image and text pairs
- fine-tune with QLoRA without changing every model weight
- compare the base model with your adapter on held-out images

You do not need to understand every detail before starting. Each lesson is short, and the deeper notes are there when you want them.

## The path

| Step | Run | What it teaches |
| --- | --- | --- |
| 0 | `python lessons/00_check_setup.py` | Check Python, PyTorch, CUDA, and GPU memory |
| 1 | `python lessons/01_run_baseline.py` | Ask the untouched model about one image |
| 2 | `python lessons/02_check_data.py` | Catch missing images and messy records early |
| 3 | `python lessons/03_train_lora.py` | Train a small adapter on your domain |
| 4 | `python lessons/04_compare_models.py` | Save base and tuned answers side by side |

Start with [the walkthrough](docs/walkthrough.md) when you are ready to run things.

## Quick setup

Python 3.11 or newer is a good place to start. Create an environment, use the [PyTorch install picker](https://pytorch.org/get-started/locally/) to install matching `torch` and `torchvision` builds for your machine, then install this project:

```bash
python -m venv .venv
source .venv/bin/activate

# Run the PyTorch command you copied from the install picker first.
pip install -e .
```

The Qwen processor imports Torchvision when opening an image. The model is downloaded from Hugging Face the first time you use it. If the download asks for a token, run `huggingface-cli login` once.

## Your data in one glance

Every line in a dataset file is one image, one question, and the answer you want the model to learn:

```json
{"image":"sample_001.jpg","question":"Describe this outfit for a product page.","answer":"A short turquoise dress with a red geometric print, fitted waist, and flared skirt."}
```

Images live beside the sample data in `data/samples/images/`. Training and evaluation examples are kept separate so you do not test the model on pictures it already saw.

Read [bringing your own data](docs/your-data.md) before building a real dataset. Label quality matters much more than clever training settings.

## Repo map

```text
practical-vlm-finetuning/
├── lessons/                 # the five files to follow in order
├── src/vlm_finetune/        # reusable loading, data, training, and evaluation code
├── data/samples/            # two tiny examples that document the format
├── docs/                    # friendly explanations and practical advice
└── outputs/                 # created locally and ignored by git
```

## Make it yours

Fashion is just the demo. Change the prompt, replace the two JSONL files and images, then keep the rest of the flow. The code has no fashion-only training logic hiding inside it.

That is the whole idea: understand the path once, then reuse it for a domain you actually care about.

## Sample image terms

The original code and documentation are available under the [MIT License](LICENSE). The two sample photos in `data/samples/images/` have no documented reuse licence, so they are excluded from the MIT grant. Replace them with images you have permission to use for your own project.

## Try the two sample records

After the [setup](#quick-setup), run these from the repo root. The first command reads the training example and the second reads the held-out example.

```bash
python lessons/02_check_data.py
python lessons/02_check_data.py --data data/samples/eval.jsonl
```

Each should print `Nice, all 1 record(s) look ready.` To get the first caption for the held-out image, run:

```bash
python lessons/01_run_baseline.py --image data/samples/images/sample_002.jpg --prompt "Describe this outfit for a fashion product page."
```

If something goes sideways, [the troubleshooting page](docs/troubleshooting.md) covers the common bumps without sending you down a rabbit hole.

## Training limits

- A fine-tune changes behavior and vocabulary. It does not magically add clean knowledge that is missing from your labels.
- Keep a test set that training never touches.
- Start with 50 to 100 carefully checked examples to test the idea. Most real projects need hundreds or thousands.
- Compare against the base model. A lower training loss does not always mean better answers.
- The default 4-bit setup is meant to lower memory use, but you still need a CUDA GPU for training.

CI checks the dataset reader and the sample data on a CPU (`python -m pytest`, run with `PYTHONPATH=src`). It does not train, and this repo publishes no accuracy numbers: two sample images cannot support any.

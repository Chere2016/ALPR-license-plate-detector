# License plate detector

The first stage of an automatic license plate recognition (ALPR) system: it finds where the license plate is in a photo of a car. Reading the characters on the plate would be the next stage, which is not in this repo.

I trained YOLOv8 on CCPD2019 (the Chinese City Parking Dataset) and tested it on CCPD's hardest subsets: blur, bad weather and mud, night, very near or far cars, and rotated plates.

![Sample images with their plate boxes](assets/label_check.jpg)

*Plate boxes made from the dataset's file names, drawn on sample images to check that the training labels were correct.*

## Results

Final model: YOLOv8 medium, trained for 100 epochs. Each subset below is part of CCPD's official test split, so the model never trained on these images.

| Subset | What makes it hard | Images | mAP50 | mAP50-95 |
|---|---|---|---|---|
| `ccpd_blur` | Motion blur | 20,611 | 0.9931 | 0.8316 |
| `ccpd_challenge` | Rain, snow, mud and other hard cases | 50,003 | 0.9905 | 0.8668 |
| `ccpd_db` | Very dark or very bright light | 10,132 | 0.9907 | 0.7703 |
| `ccpd_fn` | Cars very near or far from the camera | 20,967 | 0.9889 | 0.8414 |
| `ccpd_rotate` | Strongly rotated plates | 10,053 | 0.9933 | 0.9074 |

**How to read this:**
- **mAP50** counts a detection as right when its box overlaps the true box by at least 50%. About 99% on every subset means the model almost always finds the plate.
- **mAP50-95** also asks for tighter boxes, averaging over overlaps from 50% to 95%. It is lowest at night (0.77), so the boxes are less exact in bad light.

## How it works

1. **Get the data:** `scripts/download_data.sh` downloads CCPD2019 from Kaggle (about 13 GB).
2. **Build the dataset:** CCPD stores each plate's box in the image file name. `src/data_prep/build_dataset.py` turns those into YOLO label files and uses CCPD's official train, validation and test splits. It links to the images instead of copying them, which saves about 10 GB.
3. **Train:** `src/train.py` trains YOLOv8 with the settings in `configs/`:
   - v1: YOLOv8 small, 50 epochs (baseline)
   - v2: YOLOv8 medium, 100 epochs, stronger augmentation for blur and dark images (**final model**)
   - v3: YOLOv8 large, the next experiment
4. **Evaluate:** `src/evaluate.py` scores the model on each test subset separately.
5. **Export:** `src/export.py` converts the model to ONNX, with flexible input sizes, so it can run outside PyTorch.
6. **Predict:** `src/infer.py` draws the predicted boxes on new images.

Training runs were tracked with Weights & Biases.

## Run it yourself

```bash
pip install -r requirements.txt
bash scripts/download_data.sh            # needs a Kaggle API key
python src/data_prep/build_dataset.py --config configs/data_config.yaml
python src/train.py --train-config configs/train_config_v2.yaml
python src/evaluate.py --weights runs/detect/<run_name>/weights/best.pt --device 0
python src/export.py --weights runs/detect/<run_name>/weights/best.pt --output_dir models --dynamic
python src/infer.py --weights models/best.onnx --source data/processed/images/test
```

The training configs use GPU 1 (`device: 1`). Change this to `0` on a machine with one GPU.

## Limitations and next steps

- **One country and one dataset:** CCPD has Chinese plates from one region, so plates from other countries need new training data.
- **Detection only:** the next stage is reading the characters on each plate.
- **Not every subset is reported:** the weather and tilt subsets aren't in the table yet.
- **Next steps:** add character recognition, measure speed for the ONNX model, and test on plates from other countries.

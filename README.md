# Object Detection Model Comparison: YOLO26 vs. Faster R-CNN vs. SSD

**MSBA 503: Advanced Analytics for AI, Take-Home Assignment (Module 4: Image Analytics)**
**Author:** Abigail Gutierrez

This project compares three pre-trained deep learning object detectors on the same 10 real-world images. It compares their **speed**, the **objects they detect**, and their **detection probabilities**. It also derives additional features from the detection outputs, such as people count, scene type and clutter.

| Model | Approach | Backbone | Library |
|---|---|---|---|
| **YOLO26n** | One-stage: detects and classifies in a single forward pass, NMS-free | YOLO26 nano | `ultralytics` |
| **Faster R-CNN v2** | Two-stage: a Region Proposal Network proposes regions, then a head classifies them | ResNet-50 FPN | `torchvision` |
| **SSD300** | One-stage: multi-scale default boxes | VGG-16 | `torchvision` |

All three models are pre-trained on the **COCO** dataset (80 object classes), so they recognize the same set of objects.

---

## Results

The notebook ran on a Google Colab T4 GPU, using 10 images with a confidence threshold of 0.50.

| Model | Avg time (s/image) | Objects detected | Avg probability | Images with no detections |
|---|---|---|---|---|
| YOLO26n | 0.506 | 18 | 0.671 | 3 / 10 |
| Faster R-CNN | 0.597 | 125 | 0.797 | 0 / 10 |
| SSD300 | 0.442 | 14 | 0.731 | 4 / 10 |

**Key findings**

- **Faster R-CNN was the most thorough.** It found 7× more objects than YOLO26n, detected something in every image, and had the highest average probability. In the room with guitars, it found 34 objects (mostly books) while the other two models found none.
- **The one-stage models were faster.** SSD300 and YOLO26n each took about half a second per image, compared with 0.60 s for Faster R-CNN. This matches the speed-versus-accuracy trade-off between one-stage and two-stage detectors.
- **All models are limited by their training classes.** Objects that are not in COCO, such as rubber ducks and Christmas décor, were missed or mislabeled. For example, the rubber ducks were labeled "sports ball" and "hair drier," and SSD300 labeled the cat a "bear."

The full per-image tables, charts, and annotated images are printed in the notebook.

---

## Repository contents

| File | Description |
|---|---|
| `object_detection_comparison_colab.ipynb` | Main notebook with commented code and all printed outputs, tables, and charts |
| `requirements.txt` | Python packages (needed only for running locally, since Colab installs them in the first cell) |
| `images/` | The 10 Unsplash images used in this analysis |
| `image_sources.csv` | Source URL for each image |

The 10 images used are in the `images/` folder. To use your own images, follow the guidelines below.

---

## What images to use

- **How many:** at least **10**. This project used 10, and 10 to 15 works well.
- **Format:** `.jpg`, `.jpeg`, `.png`, or `.webp`. Any resolution works; this project used high-resolution Unsplash photos (about 2,000 to 7,000 px).
- **Source:** free-license sites such as [Unsplash](https://unsplash.com) or [Pexels](https://www.pexels.com). Record each file name and URL in `image_sources.csv` (columns: `file,source_url`).
- **Content:** include objects from the 80 COCO classes, such as person, cat, dog, cup, bowl, chair, couch, book, laptop, potted plant, umbrella, orange, and dining table. For a meaningful comparison, mix in:
  - **Busy scenes** with many small objects (bookshelves, a breakfast table, a cluttered desk)
  - **Simple scenes** with one clear object (a cat, fruit)
  - **People** (also tests face detection)
  - **Hard cases:** objects outside COCO (toys, holiday decorations), unusual angles, or strong lighting

The 10 images used here were: a breakfast table, lemons, a desk with a globe, a Christmas flat-lay, shelves with plants, rubber ducks, a beach umbrella, a bedroom with a laptop, a cat on a fence, and a room with guitars.

---

## How to run (Google Colab, recommended)

1. Open [Google Colab](https://colab.research.google.com), choose **File → Upload notebook**, and select `object_detection_comparison_colab.ipynb`.
2. *(Optional)* Choose **Runtime → Change runtime type → T4 GPU** so the notebook runs faster.
3. Run the first code cell. It installs `ultralytics`, then opens a file picker. Select all your images, plus `image_sources.csv` if you have one.
4. Choose **Runtime → Run all**. Model weights download automatically (YOLO26n ≈ 5 MB, Faster R-CNN ≈ 167 MB, SSD300 ≈ 136 MB).
5. Results print in the notebook, and annotated images are saved to `outputs/`.

**Running locally:** run `pip install -r requirements.txt`, put the images in a folder named `images/` next to the notebook, and skip the Colab upload cell.

---

## Method

1. **Detection:** each model returns `(class, probability, bounding box)` for every object with probability ≥ 0.50.
2. **Timing:** the notebook uses `time.perf_counter()` to time preprocessing, inference, and post-processing for each image. It runs each model once on a warm-up image first, so model loading time is not counted.
3. **Comparison:** for each image and model, the notebook records the time, the number of objects and classes, and the mean, max, and min probability. It then summarizes these per model and plots them.
4. **Extra features (Part A(ii)):** derived from the detection outputs.

| Feature | How it was derived | Why it is useful |
|---|---|---|
| People count | Number of `person` detections (a person appears in 3 of 10 images) | Crowd and foot-traffic counting |
| Scene type | Objects that appear together (food/dining, indoor home, outdoor) | Automatic image tagging and search |
| Clutter | Objects per image (2 to 34 for Faster R-CNN) | Spotting busy or complex scenes |

Simple pixel statistics, such as brightness, sharpness and dominant colors, could also be measured with OpenCV without deep learning.

---

## Acknowledgments

- Pre-trained models from [Ultralytics YOLO](https://docs.ultralytics.com) and [torchvision](https://pytorch.org/vision/stable/models.html)
- Images from [Unsplash](https://unsplash.com); credits are listed in `image_sources.csv`
- Course material: MSBA 503 Module 4 lecture notes (Dr. Mayukh Majumdar)

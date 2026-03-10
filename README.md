# 👗 Fashion Image Similarity & Recommendation System

A deep learning-based image similarity engine that uses a pretrained **ResNet-18** model to extract visual embeddings from fashion product images, then recommends visually similar items using **Cosine Similarity**.

---

## 📌 Project Overview

This project builds a content-based image recommendation system on the [Fashion Product Images (Small)](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small) dataset from Kaggle. Given a fashion item image, the system finds and displays the most visually similar products from the dataset.

---

## 🗂️ Project Structure

```
├── fashion-product-images-small/
│   ├── images/               # Dataset product images
│   └── styles.csv            # Product metadata
├── Test_data/                # User-supplied query images
├── Image_Similarity.ipynb    # Main notebook
└── README.md
```

---

## ⚙️ How It Works

1. **Feature Extraction** — A pretrained ResNet-18 model (trained on ImageNet) is used. The output of its `avgpool` layer is captured via a forward hook, producing a **512-dimensional embedding** for each image.

2. **Embedding Storage** — Embeddings are computed for the first 5,000 products and saved to `df_embs.csv` for reuse.

3. **Similarity Calculation** — Cosine similarity is computed between embeddings to find the most visually similar items.

4. **Recommendation & Visualization** — Top-N similar images are displayed in a grid alongside the query image.

---

## 🧰 Tech Stack

| Tool | Purpose |
|---|---|
| PyTorch + TorchVision | ResNet-18 feature extraction |
| Pillow (PIL) | Image loading and preprocessing |
| scikit-learn | Cosine similarity computation |
| Pandas + NumPy | Data handling |
| OpenCV (cv2) | Image display |
| Matplotlib | Visualization |
| Swifter | Parallel embedding computation |

---

## 🚀 Getting Started

### 1. Install Dependencies

```bash
pip install torch torchvision pillow opencv-python scikit-learn pandas numpy matplotlib swifter torchinfo
```

### 2. Download the Dataset

```python
import kagglehub
dataset_path = kagglehub.dataset_download("paramaggarwal/fashion-product-images-small")
```

Or manually download from [Kaggle](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small) and place it in the project root.

### 3. Run the Notebook

Open `Image_Similarity.ipynb` and run all cells in order.

- Embeddings will be computed and saved to `df_embs.csv`
- To skip recomputing, load `df_embs.csv` directly on subsequent runs

---

## 🔍 Usage

### Recommend Similar Items from Dataset

```python
rec_idx, rec_sim = recomend_images(input_idx=10, top_n=6)
Rec_viz_image(10)
```

### Query with Your Own Image

Place your image in the `Test_data/` folder, then:

```python
user_input("your_image.jpg")
```

This will display the input image alongside the top 10 most visually similar products from the dataset.

---

## 🧠 Model Details

- **Architecture**: ResNet-18 (pretrained on ImageNet)
- **Extracted Layer**: `avgpool` — output shape `(1, 512, 1, 1)`
- **Embedding Size**: 512 dimensions
- **Input Size**: 224 × 224 RGB
- **Normalization**: ImageNet mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`

---

## 📊 Example Output

Given a query image of a T-shirt, the system returns the 6 most visually similar fashion items from the dataset ranked by cosine similarity score.

---

## ⚠️ Notes

- The model is set to **eval mode** (`resnetmodel.eval()`) during inference — this is critical for consistent embeddings.
- `torch.no_grad()` is used during inference to disable gradient computation.
- Embeddings are cloned (`.clone()`) after extraction to ensure each image has an independent tensor.
- Missing images are tracked in `missing_img` and skipped gracefully.

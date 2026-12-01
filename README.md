# brain-mri-classification


Can a neural network classify a brain MRI image as **tumor** or **no tumor** from its pixels? This project compares two ways of answering that question. A feedforward neural network (FFNN) receives the image as a flat list of pixel values. A convolutional neural network (CNN) first learns patterns in small patches of the image.

At the same learning rate, the CNN reduced validation errors from **44 to 21**. The final CNN achieved a **tumor F1 score of 0.9679** on the official test set.

[View the notebook and saved results](./Brain_MRI_Classification.ipynb) · [Read the full report (PDF)](./Brain_MRI_Classification_Report.pdf)

## Dataset

The study uses version 2 of Masoud Nickparvar’s Brain Tumor MRI Dataset. It contains **7,200 images** organized into four folders. The original folder determines the binary target used for training.

| Source folder | Target | Training images | Test images |
|---|---|---:|---:|
| `glioma` | 1 · Tumor | 1,400 | 400 |
| `meningioma` | 1 · Tumor | 1,400 | 400 |
| `pituitary` | 1 · Tumor | 1,400 | 400 |
| `notumor` | 0 · No tumor | 1,400 | 400 |
| **Total** | | **5,600** | **1,600** |

Combining the three tumor folders makes **75% of the images tumor-positive**. A classifier that always predicts tumor would therefore reach 75% accuracy while misclassifying every no-tumor image. For this reason, the evaluation reports false positives and false negatives alongside accuracy and tumor F1.

[Dataset on Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset/versions/2) · [Dataset license (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)

## From MRI files to model inputs

1. **Check for duplicates.** The 5,600 original training files contained 5,410 distinct images when compared by dimensions and decoded RGB pixel values.
2. **Create the validation set.** Within each source folder, files with identical pixels were kept together. This produced 4,480 fitting images and 1,120 validation images, with no exact pixel matches between them.
3. **Prepare the tensors.** Each image was converted to RGB, resized to 64 × 64 pixels using bilinear interpolation, and scaled from 0–255 to 0–1 by dividing by 255. Each input tensor has shape `(3, 64, 64)`, with one channel each for red, green, and blue.

## The two architectures

| Model | How it processes one image | Trainable parameters |
|---|---|---:|
| FFNN | Flattens the image into 12,288 values, passes them through 64 hidden neurons with ReLU, then produces two class scores. | 786,626 |
| CNN | Applies twelve 3 × 3 filters, ReLU, and 2 × 2 max pooling. It flattens the resulting feature maps and uses the same 64-neuron classifier to produce two class scores. | 786,962 |

Both models use the larger output score to predict the class. The CNN reuses each filter across image locations. This lets it respond to a local pattern in different parts of a scan while adding only **336 parameters** to the baseline.

## Training and model selection

All runs used the same split, random seed of 42, batch size of 64, unweighted cross-entropy loss, and AdamW optimizer. Tumor F1 was measured after every epoch. Training stopped after eight epochs without improvement, and the checkpoint with the highest validation F1 was restored.

| Model | Learning rate | Selected epoch | Validation tumor F1 | False positives | Missed tumors |
|---|---:|---:|---:|---:|---:|
| FFNN | 0.0005 | 5 | 0.9737 | 19 | 25 |
| CNN | 0.0005 | 14 | 0.9875 | 12 | 9 |
| CNN | 0.001 | 20 | **0.9881** | **11** | **9** |

The architecture change accounted for the larger improvement. At the same learning rate, the CNN missed 16 fewer tumors and raised seven fewer false alarms. Doubling the CNN learning rate corrected one additional false positive. The epoch-20 CNN was selected before evaluating the official test set.

## Test results

| Evaluation | Images | Tumor precision | Tumor recall | Tumor F1 | Accuracy |
|---|---:|---:|---:|---:|---:|
| Official test set | 1,600 | 0.9947 | 0.9425 | 0.9679 | 95.31% |
| Unique test images with no exact match in the original training folder | 1,468 | 0.9941 | 0.9461 | 0.9696 | 95.64% |

On the official test set, the model correctly identified **1,131 of 1,200 tumor images** and **394 of 400 no-tumor images**. The 69 missed tumors came from the glioma folder (46) and the meningioma folder (23). Six no-tumor images were classified as tumor.

### Why there are two test results

After scoring, an audit found that **114 official test files** had exactly the same decoded pixels as images in the original training folder. Of those files, 99 matched the fitting set and 15 matched validation. The second row reuses the saved predictions after excluding those files and counting each remaining test image fingerprint once.

Exact pixel comparisons cannot establish whether different scans came from the same patient. These results measure image-level performance on this dataset. Clinical performance and generalization to other hospitals or scanners were not evaluated.

## Run the notebook in Google Colab

1. Open `Brain_MRI_Classification.ipynb` in this repository and copy its GitHub URL.
2. In [Google Colab](https://colab.research.google.com/), choose **File → Open notebook → GitHub**, paste the URL, and open the notebook.
3. Choose **Runtime → Run all**. The first code cell downloads the dataset from Kaggle.

The published results were obtained on CPU using dataset version 2. The notebook requests the latest release by default. To reproduce the study if Kaggle publishes a newer version, use `masoudnickparvar/brain-tumor-mri-dataset/versions/2` as the dataset handle in the download cell. The full report records the software versions, validation split fingerprint, and per-epoch results.

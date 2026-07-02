# SalesCode AI – Spot the Fake Photo

The task was to determine whether an image is :-

- a real photo
- a photo of another screen (recaptured image)
  (Instead of returning only a label, the model outputs a score between 0 and 1).

- Score close to (0) → Real Photo
- Score close to (1) → Photo of a Screen

## What I Did

For this project, I used **MobileNetV3 Small** with transfer learning. I chose this model because it is lightweight, fast, and suitable for applications that may eventually run on mobile devices.

I collected images for two classes:
Real – Images captured directly using a camera.
Screen– Images captured by taking a photo of another phone or laptop screen.

Before training, all images were resized to (224×224)and normalized using ImageNet statistics. During training, I also applied data augmentation so that the model could generalize better to different lighting conditions, viewing angles, and backgrounds.

## Project Structure

```
SalesCodeAI/
├── dataset/
├── models/
├── outputs/
├── src/
├── predict.py
├── train.py
├── evaluate.py
└── requirements.txt
```

##How to Run

Install the required packages:

```bash
pip install -r requirements.txt
```

Run prediction on an image:

```bash
python predict.py path/to/image.jpg
```

Example:

```bash
python predict.py dataset/real/real035.jpeg
```

Example Output:

```text
0.1563
```

A score closer to (0) means the image is likely a real photo, while a score closer to (1) means it is likely a photo of a screen.

## Training

```bash
python train.py
```

## Evaluation

```bash
python evaluate.py
```

The evaluation script generates the confusion matrix, ROC curve, training curve, and other evaluation plots inside the `outputs` folder.

## Future Improvements

If I had more time, I would train the model on a larger and more diverse dataset, including different screen types, lighting conditions, and camera devices. I would also optimize the model further for mobile deployment to reduce inference time while maintaining accuracy.

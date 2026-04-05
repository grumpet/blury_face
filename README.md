# Blury Face

Automatically detect and blur faces in images to protect privacy. Uses OpenCV's Haar Cascade face detection with elliptical blur masks for a natural-looking result.

## Features

- **Automatic Face Detection**: Detects multiple faces in images
- **Strong Blurring**: Applies Gaussian blur (121x121 kernel) to make faces completely unrecognizable
- **Elliptical Blur**: Blur is applied in an elliptical shape matching face contours for natural appearance
- **Batch Processing**: Process all images in a directory at once
- **No False Positives**: Tuned detection parameters to avoid blurring non-face objects

## Installation

1. Clone the repository:
```bash
git clone git@github.com:grumpet/blury_face.git
cd blury_face
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

1. Place your photos in the `images/` directory

2. Run the script:
```bash
python blur_faces.py
```

3. Blurred images will be saved to the `blurred_images/` directory with the same filenames

## How It Works

The script:
1. Loads all image files from the `images/` folder
2. Detects faces using OpenCV's Haar Cascade frontal face classifier
3. Adds padding around each detected face to ensure complete coverage (ears, chin, forehead)
4. Applies strong Gaussian blur (121x121 kernel with sigma=40)
5. Uses an elliptical mask to blend the blur smoothly
6. Saves the processed image to the `blurred_images/` folder

## Configuration

You can adjust the face detection sensitivity by modifying these parameters in `blur_faces.py`:

- `scaleFactor`: How much the image size is reduced at each scale (default: 1.06)
- `minNeighbors`: Number of neighbors each candidate rectangle should have (default: 10)
- `minSize`: Minimum face size to detect (default: 24x24)

For stricter detection (fewer false positives): increase `minNeighbors`
For more sensitive detection (catch more faces): decrease `minNeighbors`

## Supported Formats

- JPEG (.jpg, .jpeg)
- PNG (.png)
- BMP (.bmp)
- GIF (.gif)
- TIFF (.tiff)

## Dependencies

- opencv-python: Computer vision library for face detection and image processing
- numpy: Numerical computing library

## License

MIT

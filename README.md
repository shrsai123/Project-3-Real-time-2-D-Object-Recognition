# Project 3 - Real-time 2-D Object Recognition

This repository implements a C++ 2-D object recognition system for dark
objects on a light background. The main program thresholds each frame, cleans
the binary mask, segments foreground regions, computes region-based features,
trains an object database, and classifies new objects in still images, folders,
video files, or a live camera stream.

The project was tested with a Camo phone camera connected as camera index `1`.
The current object set contains five categories:

```text
coin
key
nail_clipper
nasa_item
spoon
```

## Camera Setup

For live recognition, I used the Camo phone-camera app to stream my phone camera
to the laptop. In OpenCV, the Camo camera appeared as camera index `1`, so the
live camera commands use:

```text
--camera 1
```

The camera was pointed at a white paper background, and each object was placed
on the paper one at a time. If the camera index changes on another machine, try
`--camera 0` or `--camera 2`.

## Files

```text
threshold_or.cpp             Main C++ recognition pipeline
threshold_or.hpp             Main pipeline structs/options
object_recognition_gui.cpp   C++ OpenCV GUI and DB manager
object_recognition_gui.hpp   GUI structs/options
explore_opencv_tools.cpp     C++ HOG/ORB/template recognition experiment
explore_opencv_tools.hpp     OpenCV experiment structs
experiment_variants.cpp      C++ feature/classifier/distance experiment
experiment_variants.hpp      Experiment table/result structs
Makefile                     Builds both C++ executables
object_model.csv             Hand-built feature database
object_embedding_model.csv   ResNet18 embedding database
resnet18-v2-7.onnx           ResNet18 network used by OpenCV DNN
my_training/                 One training image per object
test_images/                 Three evaluation images per object
```

Useful generated report folders:

```text
threshold_output/              Threshold examples
morph_output/                  Morphological cleanup examples
region_output/                 Region-map examples
feature_output/                Feature overlay examples
classification_output/         Still-image classification examples
evaluation_output/             Baseline confusion matrix and results
embedding_evaluation_output/   CNN embedding results and PCA plot
opencv_tool_exploration/       HOG/ORB/template experiment results
experiment_variants_output/    Feature/classifier/metric comparison
gui_output_cpp/                Snapshots saved from the C++ GUI
```

## Build

Install OpenCV through MSYS2 if needed:

```powershell
C:\msys64\usr\bin\pacman.exe -S --needed mingw-w64-x86_64-opencv
```

Build both C++ programs:

```powershell
$env:PATH = "C:\msys64\mingw64\bin;C:\msys64\usr\bin;$env:PATH"
mingw32-make.exe
```

This creates:

```text
threshold_or.exe
object_recognition_gui.exe
explore_opencv_tools.exe
experiment_variants.exe
```

## Main Commands

Train the hand-built feature model:

```powershell
.\threshold_or.exe --train my_training --model object_model.csv --morph 5 --no-display
```

Run live recognition with the Camo camera:

```powershell
.\threshold_or.exe --recognize --model object_model.csv --camera 1 --morph 5
```

Evaluate the hand-built feature model:

```powershell
.\threshold_or.exe --eval test_images --model object_model.csv --save-dir evaluation_output --morph 5 --no-display
```

Train the CNN embedding model:

```powershell
.\threshold_or.exe --embedding --network resnet18-v2-7.onnx --train my_training --model object_embedding_model.csv --morph 5 --no-display
```

Run live CNN embedding recognition:

```powershell
.\threshold_or.exe --embedding --network resnet18-v2-7.onnx --recognize --model object_embedding_model.csv --camera 1 --morph 5
```

Evaluate the CNN embedding model:

```powershell
.\threshold_or.exe --embedding --network resnet18-v2-7.onnx --eval test_images --model object_embedding_model.csv --save-dir embedding_evaluation_output --morph 5 --no-display
```

Useful options:

```text
--threshold value  Use a fixed threshold from 0-255 instead of auto ISODATA.
--blur odd_value   Gaussian blur size before thresholding. Default is 5.
--morph odd_value  Morphological cleanup size. Default is 3.
--min-area value   Ignore foreground components smaller than this. Default is 500.
--max-regions n    Maximum regions to label per frame. Default is 10.
--save-dir dir     Output directory. Default is threshold_output.
--embedding        Use ResNet18 CNN embeddings instead of hand-built features.
--network path     ONNX network path for --embedding.
--no-display       Process/save without opening display windows.
```

## Task Summary

### 1. Threshold the input video

Implemented in `threshold_or.cpp`.

The thresholding step is written from scratch using explicit pixel loops. For
each BGR pixel, the system computes a foreground score based on darkness and
saturation:

```text
foreground score = max(255 - gray intensity, saturation)
```

This works well for dark objects on white paper, and also helps if an object
has saturated color. The threshold can be fixed with `--threshold`, but by
default the system uses an ISODATA-style automatic threshold computed from a
sample of the frame.

Required report examples are in:

```text
threshold_output/
```

### 2. Morphological filtering

Implemented in `cleanBinary`.

After thresholding, the binary image is cleaned using:

```text
MORPH_OPEN   removes small foreground specks
MORPH_CLOSE  fills small cracks/gaps
hole filling fills enclosed black holes inside the object
```

The morphology kernel size is controlled by `--morph`. The current working
setting for the captured images is:

```powershell
--morph 5
```

Required report examples are in:

```text
morph_output/
```

### 3. Segment the image into regions

Implemented with OpenCV `connectedComponentsWithStats`.

The system segments the cleaned binary mask into connected foreground regions,
filters out regions smaller than `--min-area`, sorts the remaining regions by
area, and labels up to `--max-regions`. It can display a colored region map
where each major component has a different color.

Required report examples are in:

```text
region_output/
```

### 4. Compute features for each major region

Implemented in the feature calculation section of `threshold_or.cpp`.

For each major region, the system computes:

```text
centroid
axis of least central moment / primary orientation
axis-aligned bounding box
moment-aligned oriented bounding box
percent filled
oriented bounding-box aspect ratio
Hu moment features hu0, hu1, hu2
```

The displayed overlay shows the centroid, primary axis, axis-aligned bounding
box, and oriented bounding box. The feature vector stored in `object_model.csv`
is:

```text
[percent_filled, aspect_ratio, hu0, hu1, hu2]
```

Hu moments are converted to signed log values so the numbers are compact and
usable for nearest-neighbor distance calculations.

Required report examples are in:

```text
feature_output/
```

### 5. Collect training data

Training is supported from labeled image folders and from live camera capture.

Folder-based training:

```powershell
.\threshold_or.exe --train my_training --model object_model.csv --morph 5 --no-display
```

Live training mode:

```powershell
.\threshold_or.exe --recognize --model object_model.csv --camera 1 --morph 5
```

While running live, pressing `n` prompts for a label and appends the current
largest region's feature vector to the model CSV.

The current hand-built feature DB is:

```text
object_model.csv
```

### 6. Classify new images

The baseline classifier uses nearest neighbor with scaled Euclidean distance:

```text
distance = sqrt(sum(((x_i - sample_i) / stdev_i)^2))
```

The prediction is drawn on the output image or live camera frame. Still-image
and directory classification save annotated outputs with `*_recognized.png`.

Example:

```powershell
.\threshold_or.exe --recognize --model object_model.csv test_images --save-dir classification_output --morph 5 --no-display
```

Report classification images are in:

```text
classification_output/
recognition_output/
```

### 7. Evaluate performance

The system evaluates at least three images per object from `test_images/` and
writes a 5x5 confusion matrix.

Command:

```powershell
.\threshold_or.exe --eval test_images --model object_model.csv --save-dir evaluation_output --morph 5 --no-display
```

Baseline hand-built feature result:

```text
12/15 correct = 80.0%
```

Confusion matrix:

```text
true\pred,coin,key,nail_clipper,nasa_item,spoon
coin,3,0,0,0,0
key,0,3,0,0,0
nail_clipper,0,0,3,0,0
nasa_item,0,1,1,1,0
spoon,0,1,0,0,2
```

Outputs:

```text
evaluation_output/confusion_matrix.csv
evaluation_output/eval_results.csv
```

### 8. Demo video

The project supports a live demo through either the original OpenCV windows or
the C++ GUI.

Recommended baseline GUI demo command:

```powershell
.\object_recognition_gui.exe --camera 1 --model object_model.csv
```

Recommended ResNet embedding GUI demo command:

```powershell
.\object_recognition_gui.exe --embedding --network resnet18-v2-7.onnx --camera 1 --model object_embedding_model.csv
```

Record the screen while showing several objects under the camera. The GUI also
saves report snapshots with the `s` key.

## CNN One-shot Embedding System

The optional embedding system uses OpenCV DNN with `resnet18-v2-7.onnx`.
For each detected object, the system:

1. Uses the region centroid, moment axis, and oriented extents.
2. Rotates the original image so the object axis is aligned with the X-axis.
3. Crops the moment-aligned ROI.
4. Resizes the ROI to `224 x 224`.
5. Runs ResNet18 and extracts the 512-D global average pooling embedding.
6. Classifies with nearest neighbor using cosine distance.

Training:

```powershell
.\threshold_or.exe --embedding --network resnet18-v2-7.onnx --train my_training --model object_embedding_model.csv --morph 5 --no-display
```

Evaluation:

```powershell
.\threshold_or.exe --embedding --network resnet18-v2-7.onnx --eval test_images --model object_embedding_model.csv --save-dir embedding_evaluation_output --morph 5 --no-display
```

CNN embedding result:

```text
14/15 correct = 93.3%
```

Confusion matrix:

```text
true\pred,coin,key,nail_clipper,nasa_item,spoon
coin,3,0,0,0,0
key,0,3,0,0,0
nail_clipper,0,1,2,0,0
nasa_item,0,0,0,3,0
spoon,0,0,0,0,3
```

Outputs:

```text
embedding_evaluation_output/confusion_matrix.csv
embedding_evaluation_output/eval_results.csv
embedding_evaluation_output/embedding_vectors.csv
```

## 2-D Embedding Plot

The 512-D ResNet embeddings were projected to 2-D by centering the embedding
vectors, computing the principal eigenvectors, and projecting onto the first
two eigenvectors.

Generated files:

```text
embedding_evaluation_output/embedding_projection.png
embedding_evaluation_output/embedding_projection.csv
```

The first two components explain about:

```text
PC1: 22.1%
PC2: 19.0%
total: 41.2%
```

The plot shows that coin, NASA item, and spoon separate clearly. Key and nail
clipper are closer, which matches the only CNN embedding error:

```text
nail_clipper_02 -> key
```

## OpenCV Recognition Tools Explored

Additional OpenCV recognition tools were tested in:

```text
explore_opencv_tools.cpp
explore_opencv_tools.exe
opencv_tool_exploration/
```

Run:

```powershell
.\explore_opencv_tools.exe
```

Methods tested:

```text
HOGDescriptor nearest neighbor
ORB keypoint matching
matchTemplate on normalized binary ROIs
```

Results:

```text
HOG:       9/15 = 60.0%
Template:  8/15 = 53.3%
ORB:       7/15 = 46.7%
```

These methods were weaker than the hand-built features and the CNN embedding.
The objects are mostly dark, textureless silhouettes, so ORB has few stable
keypoints. Template matching is sensitive to rotation and scale. HOG captures
some shape information, but it is still less robust than the ResNet embedding.

## Feature, Classifier, and Distance Experiments

Additional experiments were run in:

```text
experiment_variants.cpp
experiment_variants.exe
experiment_variants_output/
```

Run:

```powershell
.\experiment_variants.exe
```

The program compares feature subsets, distance metrics, PCA-reduced embeddings,
and the OpenCV descriptor experiments. It also draws the summary chart directly
with OpenCV, so Python/matplotlib is not required for this experiment.

Best results:

```text
ResNet18 full 512-D embedding + cosine distance:        14/15 = 93.3%
ResNet18 full 512-D embedding + scaled Euclidean:       14/15 = 93.3%
ResNet18 PCA 3-D embedding + Euclidean distance:        14/15 = 93.3%
Hand features fill/aspect/Hu0 + Manhattan distance:     13/15 = 86.7%
Original hand features + scaled Euclidean distance:     12/15 = 80.0%
HOG descriptor:                                          9/15 = 60.0%
Template matching:                                       8/15 = 53.3%
ORB keypoint matching:                                   7/15 = 46.7%
```

Generated files:

```text
experiment_variants_output/summary.csv
experiment_variants_output/detailed_results.csv
experiment_variants_output/experiment_summary.png
```

## C++ GUI and DB Manager

The C++ GUI is implemented in:

```text
object_recognition_gui.cpp
```

Run with the hand-built Hu/moment feature database:

```powershell
.\object_recognition_gui.exe --camera 1 --model object_model.csv
```

Run with the ResNet18 embedding database:

```powershell
.\object_recognition_gui.exe --embedding --network resnet18-v2-7.onnx --camera 1 --model object_embedding_model.csv
```

The GUI shows:

```text
live recognition overlay
threshold image
colored region map
current DB table
current feature values
pipeline trackbars
```

In default mode the GUI classifies with the hand-built feature vector
`[percent_filled, aspect_ratio, hu0, hu1, hu2]`. With `--embedding`, it uses
the 512-D ResNet18 embedding and cosine nearest-neighbor distance.

Keyboard controls:

```text
a  add the current largest detected object to the DB
d  delete the selected DB row
n/p or arrow keys  select next/previous DB row
r  reload the model CSV
w  write/save the model CSV
s  save input/threshold/overlay snapshots to gui_output_cpp
q or Esc  quit
```

When pressing `a`, type the new object label in the terminal and press Enter.
The DB is saved in the same CSV format used by `threshold_or.exe`.

## Report Notes

The system type is real-time camera recognition, tested with Camo phone camera
index `1`. It can also process still images, directories, and videos.

The strongest system is the CNN one-shot embedding system:

```text
ResNet18 embedding: 93.3%
baseline hand-built features: 80.0%
```

The baseline hand-built feature system is still important because it implements
the assignment pipeline directly: thresholding, morphology, connected
components, region moments, oriented boxes, training, and scaled Euclidean
classification.
#   P r o j e c t - 3 - R e a l - t i m e - 2 - D - O b j e c t - R e c o g n i t i o n  
 
import urllib.request
import os

base_dir = r"c:\Users\Neelanjan Dutta\OneDrive\Desktop\Drowsiness detection [OPEN CV]\models"
os.makedirs(base_dir, exist_ok=True)

urls = [
    ("deploy.prototxt", "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt"),
    ("res10_300x300_ssd_iter_140000.caffemodel", "https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel")
]

for filename, url in urls:
    filepath = os.path.join(base_dir, filename)
    print(f"Downloading {filename}...")
    urllib.request.urlretrieve(url, filepath)
    print("Done!")
